library(shiny)
library(ggplot2)
library(dplyr)

# Define UI for application
ui <- fluidPage(
  titlePanel("Heterogeneous Agents Economy Model"),
  
  sidebarLayout(
    sidebarPanel(
      h3("Model Parameters"),
      
      sliderInput(
        "beta",
        "Discount Factor (beta):",
        min = 0,
        max = 1,
        value = 0.99322,
        step = 0.001
      ),
      
      sliderInput(
        "sigma",
        "Risk Aversion (sigma):",
        min = 0,
        max = 4,
        value = 1.5,
        step = 0.1
      ),
      
      sliderInput(
        "p0",
        "Transition Probability p0:",
        min = 0,
        max = 1,
        value = 0.925,
        step = 0.01
      ),
      
      sliderInput(
        "p1",
        "Transition Probability p1:",
        min = 0,
        max = 1,
        value = 0.5,
        step = 0.01
      ),
      
      sliderInput(
        "q_star",
        "Asset Price (q_star):",
        min = 0.9
        max = 1.1,
        value = 1.0124,
        step = 0.0001
      ),
      
      hr(),
      actionButton("run_model", "Run Model", class = "btn-primary btn-lg"),
      textOutput("status")
    ),
    
    mainPanel(
      tabsetPanel(
        tabPanel("Asset Grid vs Consumption",
          plotOutput("plot_ac", height = "600px")
        ),
        tabPanel("Policy Function",
          plotOutput("plot_policy", height = "600px")
        ),
        tabPanel("Distribution",
          plotOutput("plot_distribution", height = "600px")
        ),
        tabPanel("Value Function Derivative",
          plotOutput("plot_dv", height = "600px")
        ),
        tabPanel("Initial Distribution",
          plotOutput("plot_f1", height = "600px")
        ),
        tabPanel("Summary",
          verbatimTextOutput("summary_stats")
        )
      )
    )
  )
)

# Define server logic
server <- function(input, output, session) {
  
  # Reactive value to store model results
  model_results <- reactiveVal(NULL)
  
  # Helper functions translated from Python
  
  # LHS of Euler equation
  LHS <- function(y, x, q, sigma, e) {
    return(-q * (x - q * y + e) ^ (-sigma))
  }
  
  # RHS of Euler equation (with linear interpolation)
  RHS <- function(y, DV, a) {
    return(approx(a, DV, xout = y, rule = 2)$y)
  }
  
  # Euler equation residual
  eulerp3x <- function(y, x, DV, a, q, sigma, e) {
    c_val <- x - q * y + e
    
    if (c_val <= 0) {
      return(1e10)
    }
    
    lhs_val <- LHS(y, x, q, sigma, e)
    rhs_val <- RHS(y, DV, a)
    f <- abs(lhs_val + rhs_val)
    return(f)
  }
  
  # Policy iteration function
  policy_iteration <- function(q, beta, sigma, e, p, a, tol_iter = 1e-4) {
    NX <- length(a)
    dbt <- min(a)
    
    y1 <- matrix(0, nrow = NX, ncol = 2)
    y <- matrix(0, nrow = NX, ncol = 2)
    DV <- matrix(0, nrow = NX, ncol = 2)
    DV1 <- rep(0, NX)
    DV2 <- rep(0, NX)
    
    test <- 10.0
    iter_count <- 0
    limit_iter <- 100
    
    while (test >= tol_iter && iter_count < limit_iter) {
      for (i in 1:NX) {
        # High endowment shock
        res_h <- optimize(
          function(y_val) eulerp3x(y_val, a[i], DV1, a, q, sigma, e[1]),
          interval = c(dbt, (a[i] + e[1]) / q),
          tol = 1e-6
        )
        aopt_h <- res_h$minimum
        y1[i, 1] <- aopt_h
        DV[i, 1] <- (a[i] + e[1] - aopt_h * q) ^ (-sigma)
        
        # Low endowment shock
        res_l <- optimize(
          function(y_val) eulerp3x(y_val, a[i], DV2, a, q, sigma, e[2]),
          interval = c(dbt, (a[i] + e[2]) / q),
          tol = 1e-6
        )
        aopt_l <- res_l$minimum
        y1[i, 2] <- aopt_l
        DV[i, 2] <- (a[i] + e[2] - aopt_l * q) ^ (-sigma)
      }
      
      # Expected derivative of value function
      DV1[] <- beta * (p[1, 1] * DV[, 1] + p[1, 2] * DV[, 2])
      DV2[] <- beta * (p[2, 1] * DV[, 1] + p[2, 2] * DV[, 2])
      
      # Convergence measure
      test <- max(abs(y1 - y))
      y <- y1
      iter_count <- iter_count + 1
    }
    
    return(list(y = y, test = test, iter_count = iter_count, DV = DV))
  }
  
  # Invert decision rule
  invert_policy <- function(a, y) {
    a_lower <- min(a)
    NX <- length(a)
    y_inv <- matrix(0, nrow = NX, ncol = 2)
    
    for (i in 1:2) {
      y_col <- y[, i]
      k <- which(y_col == a_lower)
      
      if (length(k) > 0) {
        k_max <- max(k)
        y_inv[1:k_max, i] <- a[k_max]
        
        if (k_max < NX) {
          x_interp <- y_col[(k_max + 1):NX]
          y_interp <- a[(k_max + 1):NX]
          
          if (length(x_interp) > 1) {
            f <- approxfun(x_interp, y_interp, rule = 2)
            y_inv[(k_max + 1):NX, i] <- f(a[(k_max + 1):NX])
          } else if (length(x_interp) == 1) {
            y_inv[(k_max + 1):NX, i] <- y_interp[1]
          }
        }
      } else {
        if (length(unique(y_col)) > 1) {
          f <- approxfun(y_col, a, rule = 2)
          y_inv[, i] <- f(a)
        } else {
          y_inv[, i] <- mean(a)
        }
      }
    }
    
    return(y_inv)
  }
  
  # Update distribution function
  update_distribution <- function(Fguess, p, a, yinv) {
    NA <- length(a)
    a_upper <- max(a)
    a_lower <- min(a)
    
    F_upper <- apply(Fguess, 2, max)
    F <- matrix(0, nrow = NA, ncol = 2)
    
    for (j in 1:NA) {
      for (i in 1:2) {
        y_val <- yinv[j, i]
        
        if (a_lower < y_val && y_val < a_upper) {
          k_idx <- findInterval(y_val, a, rightmost.closed = TRUE)
          if (k_idx == 0) k_idx <- 1
          if (k_idx > NA) k_idx <- NA - 1
          
          r <- a[k_idx] - y_val
          
          # Linear interpolation
          a_interp <- a[c(k_idx, k_idx + 1)]
          F_interp <- Fguess[c(k_idx, k_idx + 1), i]
          
          val <- approx(a_interp, F_interp, xout = y_val, rule = 2)$y
          term <- if (r == 0) Fguess[k_idx, i] else val
          
          F[j, i] <- p[1, i] * term + p[2, i] * F_upper[i]
        } else if (y_val <= a_lower) {
          F[j, i] <- 0
        } else {
          F[j, i] <- p[1, i] * F_upper[1] + p[2, i] * F_upper[2]
        }
      }
    }
    
    return(F)
  }
  
  # Compute stationary distribution
  compute_stationary_distribution <- function(a, y, p, tol = 1e-8) {
    common_factor <- (a - min(a)) / (2 * (max(a) - min(a)))
    F1 <- matrix(common_factor, nrow = length(a), ncol = 2)
    
    me <- tol + 1.0
    iter <- 0
    max_iter <- 1000
    
    while (me > tol && iter < max_iter) {
      yinv <- invert_policy(a, y)
      F <- update_distribution(F1, p, a, yinv)
      
      me <- max(abs(F1 - F))
      F1 <- F
      iter <- iter + 1
    }
    
    return(F1)
  }
  
  # Calculate consumption
  calculate_consumption <- function(a, y, q, e) {
    c_vals <- matrix(0, nrow = length(a), ncol = 2)
    
    for (i in 1:length(a)) {
      c_vals[i, 1] <- a[i] - q * y[i, 1] + e[1]
      c_vals[i, 2] <- a[i] - q * y[i, 2] + e[2]
    }
    
    return(c_vals)
  }
  
  # Main model computation
  compute_model <- function() {
    # Parameters
    NX <- 750
    dbt <- -2.0
    a <- seq(dbt, 6, length.out = NX)
    e <- c(1.0, 0.1)
    
    # Transition matrix
    p0 <- input$p0
    p1 <- input$p1
    p <- matrix(c(p0, 1 - p0, p1, 1 - p1), nrow = 2, byrow = TRUE)
    
    # Run policy iteration
    policy_res <- policy_iteration(
      q = input$q_star,
      beta = input$beta,
      sigma = input$sigma,
      e = e,
      p = p,
      a = a
    )
    
    y <- policy_res$y
    DV <- policy_res$DV
    
    # Calculate consumption
    c_mat <- calculate_consumption(a, y, input$q_star, e)
    
    # Initial distribution (before stationary iteration)
    common_factor <- (a - min(a)) / (2 * (max(a) - min(a)))
    F1 <- matrix(common_factor, nrow = length(a), ncol = 2)
    
    # Compute stationary distribution
    F_stat <- compute_stationary_distribution(a, y, p, tol = 1e-7)
    
    return(list(
      a = a,
      y = y,
      c = c_mat,
      F = F_stat,
      DV = DV,
      F1 = F1,
      p = p,
      iter_count = policy_res$iter_count
    ))
  }
  
  # Handle Run Model button click
  observeEvent(input$run_model, {
    output$status <- renderText({
      "Computing model... this may take a moment"
    })
    
    tryCatch({
      results <- compute_model()
      model_results(results)
      
      output$status <- renderText({
        paste("Model computed successfully! (", results$iter_count, "iterations)")
      })
    }, error = function(e) {
      output$status <- renderText({
        paste("Error:", conditionMessage(e))
      })
    })
  })
  
  # Plot 1: Asset Grid vs Consumption
  output$plot_ac <- renderPlot({
    results <- model_results()
    if (is.null(results)) return(NULL)
    
    df <- data.frame(
      a = results$a,
      c_high = results$c[, 1],
      c_low = results$c[, 2]
    )
    
    ggplot(df, aes(x = a)) +
      geom_line(aes(y = c_high, color = "High Income"), size = 1) +
      geom_line(aes(y = c_low, color = "Low Income"), size = 1) +
      labs(
        title = "Consumption by Asset Level and Income State",
        x = "Assets (a)",
        y = "Consumption (c)",
        color = "State"
      ) +
      theme_minimal() +
      theme(text = element_text(size = 12))
  })
  
  # Plot 2: Policy Function
  output$plot_policy <- renderPlot({
    results <- model_results()
    if (is.null(results)) return(NULL)
    
    df <- data.frame(
      a = results$a,
      y_high = results$y[, 1],
      y_low = results$y[, 2]
    )
    
    ggplot(df, aes(x = a)) +
      geom_line(aes(y = y_high, color = "High Income"), size = 1) +
      geom_line(aes(y = y_low, color = "Low Income"), size = 1) +
      geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "gray") +
      labs(
        title = "Optimal Policy Function (Next Period Assets)",
        x = "Current Assets (a)",
        y = "Next Period Assets (y)",
        color = "State"
      ) +
      theme_minimal() +
      theme(text = element_text(size = 12))
  })
  
  # Plot 3: Asset Distribution
  output$plot_distribution <- renderPlot({
    results <- model_results()
    if (is.null(results)) return(NULL)
    
    df <- data.frame(
      a = results$a,
      F_high = results$F[, 1],
      F_low = results$F[, 2]
    )
    
    ggplot(df, aes(x = a)) +
      geom_line(aes(y = F_high, color = "High Income"), size = 1) +
      geom_line(aes(y = F_low, color = "Low Income"), size = 1) +
      labs(
        title = "Stationary Asset Distribution",
        x = "Assets (a)",
        y = "Distribution (F)",
        color = "State"
      ) +
      theme_minimal() +
      theme(text = element_text(size = 12))
  })
  
  # Plot 4: Derivative of Value Function
  output$plot_dv <- renderPlot({
    results <- model_results()
    if (is.null(results)) return(NULL)
    
    df <- data.frame(
      a = results$a,
      DV_high = results$DV[, 1],
      DV_low = results$DV[, 2]
    )
    
    ggplot(df, aes(x = a)) +
      geom_line(aes(y = DV_high, color = "High Income"), size = 1) +
      geom_line(aes(y = DV_low, color = "Low Income"), size = 1) +
      labs(
        title = "Derivative of Value Function",
        x = "Assets (a)",
        y = "DV (Marginal Utility)",
        color = "State"
      ) +
      theme_minimal() +
      theme(text = element_text(size = 12))
  })
  
  # Plot 5: Initial Distribution
  output$plot_f1 <- renderPlot({
    results <- model_results()
    if (is.null(results)) return(NULL)
    
    df <- data.frame(
      a = results$a,
      F1_high = results$F1[, 1],
      F1_low = results$F1[, 2]
    )
    
    ggplot(df, aes(x = a)) +
      geom_line(aes(y = F1_high, color = "High Income"), size = 1) +
      geom_line(aes(y = F1_low, color = "Low Income"), size = 1) +
      labs(
        title = "Initial Asset Distribution (Before Iteration)",
        x = "Assets (a)",
        y = "Initial Distribution (F1)",
        color = "State"
      ) +
      theme_minimal() +
      theme(text = element_text(size = 12))
  })
  
  # Summary statistics
  output$summary_stats <- renderPrint({
    results <- model_results()
    if (is.null(results)) {
      cat("No model results yet. Click 'Run Model' to compute.\n")
    } else {
      cat("=== Model Parameters ===\n")
      cat(sprintf("Beta (discount factor): %.5f\n", input$beta))
      cat(sprintf("Sigma (risk aversion): %.2f\n", input$sigma))
      cat(sprintf("p0 (transition prob): %.3f\n", input$p0))
      cat(sprintf("p1 (transition prob): %.3f\n", input$p1))
      cat(sprintf("Asset price (q_star): %.4f\n\n", input$q_star))
      
      cat("=== Results Summary ===\n")
      cat(sprintf("Policy iterations: %d\n", results$iter_count))
      cat(sprintf("Asset grid range: [%.2f, %.2f]\n", min(results$a), max(results$a)))
      cat(sprintf("Consumption range (High): [%.3f, %.3f]\n", 
                  min(results$c[, 1]), max(results$c[, 1])))
      cat(sprintf("Consumption range (Low): [%.3f, %.3f]\n", 
                  min(results$c[, 2]), max(results$c[, 2])))
    }
  })
}

# Run the application
shinyApp(ui = ui, server = server)
