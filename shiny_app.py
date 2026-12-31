from shiny import App, ui, render, reactive
import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import minimize_scalar
import matplotlib.pyplot as plt

# ============================================================================
# HELPER FUNCTIONS FROM NOTEBOOK
# ============================================================================

def LHS(y, x, q, sigma, e):
    """Left-hand side of Euler equation: -q * (x - q*y + e)^(-sigma)"""
    return -q * (x - q * y + e) ** (-sigma)

def RHS(y, DV, a):
    """Right-hand side of Euler equation. Linear interpolation of the derivative of the value function."""
    DV_interp = np.interp(y, a, DV)
    return DV_interp

def eulerp3x(y, x, DV, a, q, sigma, e):
    """Computes the Euler equation residual for Huggett (1993) model"""
    # Check for infeasible (negative) consumption
    if x - q * y + e < 0:
        return np.inf
    else:
        lhs_val = LHS(y, x, q, sigma, e)
        rhs_val = RHS(y, DV, a)
        f = abs(lhs_val + rhs_val)
        return f

def policy_iteration(q, beta, sigma, e, p, a, NX, dbt, tol_iter=1e-4):
    """Solves for the optimal asset policy function using Time Iteration on the Euler equation."""
    y1 = np.zeros((NX, 2))
    y = np.zeros((NX, 2))
    DV = np.zeros((NX, 2))
    DV1 = np.zeros(NX)
    DV2 = np.zeros(NX)
    
    test = 10.0
    iter_count = 0
    limit_iter = 100
    res_test_h = 0
    res_test_l = 0

    while test >= tol_iter and iter_count < limit_iter:
        for i in range(NX):
            # High endowment shock
            res_h = minimize_scalar(
                eulerp3x,
                bounds=(dbt, (a[i] + e[0]) / q),
                args=(a[i], DV1, a, q, sigma, e[0]),
                method='bounded'
            )
            aopt_h = res_h.x
            res_test_h = res_h.fun
            y1[i, 0] = aopt_h
            DV[i, 0] = (a[i] + e[0] - aopt_h * q) ** (-sigma)

            # Low endowment shock
            res_l = minimize_scalar(
                eulerp3x,
                bounds=(dbt, (a[i] + e[1]) / q),
                args=(a[i], DV2, a, q, sigma, e[1]),
                method='bounded'
            )
            aopt_l = res_l.x
            res_test_l = res_l.fun
            y1[i, 1] = aopt_l
            DV[i, 1] = (a[i] + e[1] - aopt_l * q) ** (-sigma)

        # Expected derivative of value function under each shock
        DV1[:] = beta * (p[0, 0] * DV[:, 0] + p[0, 1] * DV[:, 1])
        DV2[:] = beta * (p[1, 0] * DV[:, 0] + p[1, 1] * DV[:, 1])

        # Compute convergence measure
        test = np.max(np.abs(y1 - y))
        y[:] = y1
        iter_count += 1
        if iter_count >= limit_iter:
            break

    return y, test, iter_count, res_test_h, res_test_l, DV

def invert(a, y):
    """Inverts the decision rules based on a."""
    a_lower = np.min(a)
    NX = len(a)
    y_inv = np.zeros_like(y, dtype=y.dtype)

    for i in range(2):
        y_col = y[:, i]
        k = np.where(y_col == a_lower)[0]

        if k.size > 0:
            k_max = np.max(k)
            y_inv[0:k_max + 1, i] = a[k_max]
            
            x_interp = y_col[k_max + 1:NX]
            y_interp = a[k_max + 1:NX]
            x_new = a[k_max + 1:NX]

            if x_interp.size > 1:
                f = interp1d(x_interp, y_interp, kind='linear', fill_value='extrapolate')
                y_inv[k_max + 1:NX, i] = f(x_new)
            elif x_interp.size == 1:
                y_inv[k_max + 1:NX, i] = y_interp[0]
        else:
            if len(np.unique(y_col)) > 1:
                f = interp1d(y_col, a, kind='linear', fill_value='extrapolate')
                y_inv[:, i] = f(a)
            else:
                y_inv[:, i] = np.mean(a)

    return y_inv

def update(Fguess, p, a, yinv):
    """Updates the asset distribution (F) using interpolation and transition probabilities."""
    NA = len(a)
    a_upper = np.max(a)
    a_lower = np.min(a)

    F_upper = np.max(Fguess, axis=0)
    F = np.zeros_like(Fguess, dtype=Fguess.dtype)

    k = np.zeros(2, dtype=int)
    r = np.zeros(2)
    indic = np.zeros(2, dtype=int)

    for j in range(NA):
        for i in range(2):
            y_val = yinv[j, i]
            
            if a_lower < y_val < a_upper:
                k_idx = np.searchsorted(a, y_val, side='right')
                if k_idx == 0:
                    k_idx = 1
                k[i] = k_idx
                r[i] = a[k[i]] - y_val
                indic[i] = 0
            elif y_val <= a_lower:
                indic[i] = 1
            else:
                indic[i] = 2

        if np.array_equal(indic, [0, 0]):
            a_interp_1 = a[k[0]-1 : k[0]+1]
            F_interp_1 = Fguess[k[0]-1 : k[0]+1, 0]
            f1 = interp1d(a_interp_1, F_interp_1, kind='linear', fill_value='extrapolate')
            val1 = f1(yinv[j, 0])
            
            a_interp_2 = a[k[1]-1 : k[1]+1]
            F_interp_2 = Fguess[k[1]-1 : k[1]+1, 1]
            f2 = interp1d(a_interp_2, F_interp_2, kind='linear', fill_value='extrapolate')
            val2 = f2(yinv[j, 1])

            term1 = Fguess[k[0], 0] if r[0] == 0 else val1
            term2 = Fguess[k[1], 1] if r[1] == 0 else val2

            for i in range(2):
                F[j, i] = p[0, i] * term1 + p[1, i] * term2
                
        elif np.array_equal(indic, [1, 0]):
            a_interp_2 = a[k[1]-1 : k[1]+1]
            F_interp_2 = Fguess[k[1]-1 : k[1]+1, 1]
            f2 = interp1d(a_interp_2, F_interp_2, kind='linear', fill_value='extrapolate')
            val2 = f2(yinv[j, 1])
            term2 = Fguess[k[1], 1] if r[1] == 0 else val2
            for i in range(2):
                F[j, i] = p[1, i] * term2

        elif np.array_equal(indic, [2, 0]):
            term1 = F_upper[0]
            a_interp_2 = a[k[1]-1 : k[1]+1]
            F_interp_2 = Fguess[k[1]-1 : k[1]+1, 1]
            f2 = interp1d(a_interp_2, F_interp_2, kind='linear', fill_value='extrapolate')
            val2 = f2(yinv[j, 1])
            term2 = Fguess[k[1], 1] if r[1] == 0 else val2
            for i in range(2):
                F[j, i] = p[0, i] * term1 + p[1, i] * term2

        elif np.array_equal(indic, [0, 1]):
            a_interp_1 = a[k[0]-1 : k[0]+1]
            F_interp_1 = Fguess[k[0]-1 : k[0]+1, 0]
            f1 = interp1d(a_interp_1, F_interp_1, kind='linear', fill_value='extrapolate')
            val1 = f1(yinv[j, 0])
            term1 = Fguess[k[0], 0] if r[0] == 0 else val1
            for i in range(2):
                F[j, i] = p[0, i] * term1

        elif np.array_equal(indic, [0, 2]):
            a_interp_1 = a[k[0]-1 : k[0]+1]
            F_interp_1 = Fguess[k[0]-1 : k[0]+1, 0]
            f1 = interp1d(a_interp_1, F_interp_1, kind='linear', fill_value='extrapolate')
            val1 = f1(yinv[j, 0])
            term1 = Fguess[k[0], 0] if r[0] == 0 else val1
            term2 = F_upper[1]
            for i in range(2):
                F[j, i] = p[0, i] * term1 + p[1, i] * term2

        elif np.array_equal(indic, [2, 2]):
            term1 = F_upper[0]
            term2 = F_upper[1]
            for i in range(2):
                F[j, i] = p[0, i] * term1 + p[1, i] * term2
        else:
            for i in range(2):
                F[j, i] = 0

    return F

def compute_stationary_distribution(a, y, p, tol=0.0000000005):
    """Computes the stationary distribution using an iterative method until convergence."""
    NX = len(a)
    common_factor = (a - np.min(a)) / (2 * (np.max(a) - np.min(a)))
    F1 = np.zeros((NX, 2))
    F1[:, 0] = common_factor
    F1[:, 1] = common_factor

    me = tol + 1.0

    while me > tol:
        yinv = invert(a, y)
        F = update(F1, p, a, yinv)
        me = np.max(np.abs(F1 - F))
        F1 = F

    F_stationary = F1

    return F_stationary

# ============================================================================
# SHINY APP
# ============================================================================


app_ui = ui.page_fluid(
    ui.HTML(
        r"""
        <!-- 1. Configure MathJax options BEFORE loading the script -->
        <script type="text/javascript">
        window.MathJax = {
            tex: {
                inlineMath: [['$', '$'], ['\\(', '\\)']]
            }
        };
        </script>
        
        <!-- 2. Load the actual MathJax engine -->
        <script type="text/javascript" id="MathJax-script" async
            src="https://cdnjs.cloudflare.com/ajax/libs/mathjax/3.2.2/es5/tex-mml-chtml.js">
        </script>
        """),
    ui.h2("Heterogeneous Agents Economy Model Incomplete Insurance Economies with Endowment Shocks"),
    ui.br(),
    ui.h3("This web application was created by Luis Alberto Alaniz Castillo"),
    ui.br(),
    ui.h4("Model Description"),
    ui.br(),
    ui.p("The following shows the solution for the heterogenous agents incomplete insurance (asset market) " 
        "economy model with endowment shocks for a given asset price (q*). The model is based on the Huggett "
        "(1993) framework, which studies the behavior of agents in an economy with incomplete markets and " 
        "idiosyncratic shocks. The model incorporates a stochastic endowment process, where agents receive "
        "random income shocks that affect their consumption and savings decisions. The key features of the "
        "model include a discount factor ($\\beta$), risk aversion ($\sigma$), transition probabilities for the endowment "
        "shocks ($\pi_0$ and $\pi_1$), and an asset price q*. In this application, given an asset price (not necessarily"
        "the equilibrium one), the model is solved using Euler equation iteration to find the optimal asset "
        "policy function, the the inverse of the optimal policy function is the used to find the stationary "
        "distribution of assets across agents. The results provide insights into how agents respond to uncertainty"
        "and provides a strarting framework to study the distribution of assets (wealth) in the economy over time."
    ),
    ui.br(),
    ui.help_text(
        ui.HTML(
        r"Each period each agent receives an endowment of the one perishable consumption good in the economy. " 
        r"The endowment can either be high $e_h$ or low $e_l$. The set of possible endowment values is "
        r"$E = \{e_h, e_l \}$. Each agent's endowment follows a Markov process with stationary transition probability "
        r"$\pi(e' | e) = P(e_{t+1} = e' | e{t} = e) > 0$ for $e, e' \in E$ that is independent of all other agents' current "
        r"and past endowments. Each agent has preferences defined over stochastic processes for consumption given "
        r"by a utility function: $$E[\sum_{t=0}^{\infty}\beta^t u(c_t)]$$ "
        r"where β ∈ (0, 1) "
        r"$$u(c_t) = c^{1-\sigma} / (1-\sigma)$$ "
        r"where σ > 1 </br></br> "
        r"The arrangement investigated here allows each agent to smooth consumption by holding a single asset. "
        r"The asset can be interpreted as a credit balance with a central credit authority or as a one-period-ahead " 
        r"sure claim on consumption goods. A credit balance of a units entitles an agent to a goods this period. "
        r"To obtain a credit balance of a' units next period, an agent must pay a'q goods this period, where q is "
        r"the price ofr next-period credit balances. Credit balances must always remain above a positive credit limit. "
        r"A period budget constraint for an agent who chooses consumption and next-period credit balances, given credit "
        r"balance and endowment, is: "
        r"$$c + a'q \ge a + e$$"
        r"with $c \ge 0, a \ge a'$ "
        r"An agent's position at a point in time is described by an individual state vector"
        r"x ∈ X. x = (a, e) indicates an agent's credit balance a and endowment. The individual state space is X = A x E, "
        r"where $A = [\underline{a}, {\infty})$, $E = \{e_h, e_l \}$, and $e_h > e_l$"
        r"Let q > 0 be the constant price of credit balances each period.A functional equation that describes an agent's "
        r"decision problem is then:"
        r"$$v(a, e) = \max_{(c,a') \in \Gamma(x;q)} u(c) + \beta \sum_{e'} v(a', e'; q)\pi(e' | e)$$"
        r"where: "
        r"$$\Gamma(x;q) = {(c, a'): c + a'q \ge a + e }$$ "
        r"$$c \ge 0, a' \ge \underline{a}$$</br> "
        r"Theorem 2 in Hugget (1993) states conditions under which for given q there exists a unique stationary probability "
        r"measure $\psi$ on $(S, \beta_s)$. Note that, a transition function P induces a mapping $W: M(S) \to M(S)$, where "
        r"$M(S)$ is the space of probability measures on $(S, \beta_s)$ defined by: "
        r"$$(W\psi)(B) = \int P(s, B) d\psi$$ "
        r"for $B \in \beta_s$.</br>"
        r"This is important because we can use the mapping W to define mappings $W^n$, where $W^1\psi = W\psi$, $W^2\psi = W(W\psi)$ "
        r"and continue iterating until convergence to the stationary distribution. "
        ),   
    ),
    ui.br(),
    ui.h4("Solution Explorer"),
    ui.layout_sidebar(
        ui.sidebar(
            ui.input_slider(
                    "beta",
                    "Discount Factor (β):",
                    min=0.90,
                    max=0.99,
                    value=0.99322,
                    step=0.001
            ),
                
            ui.input_slider(
                "sigma",
                "Risk Aversion (σ):",
                min=0.5,
                max=4,
                value=1.5,
                step=0.1
            ),
            
            ui.input_slider(
                "p0",
                "Transition Probability (π₀):",
                min=0,
                max=1,
                value=0.925,
                step=0.01
            ),
            
            ui.input_slider(
                "p1",
                "Transition Probability (π₁):",
                min=0,
                max=1,
                value=0.5,
                step=0.01
            ),
            
            ui.input_slider(
                "q_star",
                "Asset Price (q*):",
                min=1.01,
                max=1.05,
                value=1.0124,
                step=0.0001
            ),
            
            ui.hr(),
            ui.input_action_button("run_model", "Compute Model", class_="btn-primary btn-lg"),
            ui.output_text("status"),
        ),
        ui.navset_tab(
                        ui.nav_panel(
                            "Summary",
                            ui.output_text_verbatim("summary_stats")
                        ),
                        ui.nav_panel(
                            "Policy Function",
                            ui.output_plot("plot_policy")
                        ),
                        ui.nav_panel(
                            "Derivative of the Value Function",
                            ui.output_plot("plot_dv")
                        ),
                        ui.nav_panel(
                            "Stationary Distribution",
                            ui.output_plot("plot_distribution")
                        ),
        ),
    ),
)

def server(input, output, session):
    # Store model results
    model_results = reactive.Value(None)
    computation_status = reactive.Value("idle")  # 'idle', 'computing', 'done'
    
    def compute_model():
        """Main model computation"""
        # Fixed parameters
        NX = 750
        dbt = -2.0
        a = np.linspace(dbt, 6, NX)
        e = np.array([1.0, 0.1])
        
        # Get parameters from sliders
        beta = input.beta()
        sigma = input.sigma()
        p0 = input.p0()
        p1 = input.p1()
        q_star = input.q_star()
        
        # Transition matrix
        p = np.array([[p0, p1], [1 - p0, 1 - p1]]).T
        
        # Run policy iteration
        y, test, iter_count, res_test_h, res_test_l, DV = policy_iteration(
            q=q_star,
            beta=beta,
            sigma=sigma,
            e=e,
            p=p,
            a=a,
            NX=NX,
            dbt=dbt
        )
        
        # Compute stationary distribution
        F3 = compute_stationary_distribution(a, y, p)
        
        return {
            "a": a,
            "y": y,
            "DV": DV,
            "F3": F3,
            "iter_count": iter_count,
            "beta": beta,
            "sigma": sigma,
            "p0": p0,
            "p1": p1,
            "q_star": q_star
        }
    
    # Handle Run Model button click
    @reactive.effect
    @reactive.event(input.run_model)
    def _():
        # 1. Set status to 'computing' so UI updates immediately
        computation_status.set("computing")
        
        # 2. Use ui.Progress for a visual loader notification
        with ui.Progress(min=1, max=100) as p:
            p.set(message="Computing model...", detail="Solving policy iteration & distribution")
            try:
                results = compute_model()
                model_results.set(results)
                computation_status.set("done")
            except Exception as e:
                print(f"Error: {e}")
                computation_status.set("idle")
    
    # Status message
    @output
    @render.text
    def status():
        state = computation_status.get()
        if state == "computing":
            return "Computing model... Please wait."
        
        results = model_results.get()
        if results is None:
            return "Ready to compute model"
        return f"Model computed successfully! ({results['iter_count']} iterations)"
    
    # Plot 1: Policy Function
    @output
    @render.plot
    def plot_policy():
        results = model_results.get()
        if results is None:
            return
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(results["a"], results["y"][:, 0], label='High Endowment Shock', linewidth=2)
        ax.plot(results["a"], results["y"][:, 1], label='Low Endowment Shock', linewidth=2)
        ax.plot(results["a"], results["a"], 'k--', label='45 degree line', linewidth=1, alpha=0.5)
        ax.set_xlabel('Assets (a)', fontsize=12)
        ax.set_ylabel('Next Period Assets (y)', fontsize=12)
        ax.set_title('Optimal Asset Policy Function', fontsize=13, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        return fig
    
    # Plot 2: Value Function Derivative
    @output
    @render.plot
    def plot_dv():
        results = model_results.get()
        if results is None:
            return
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(results["a"], results["DV"][:, 0], label='High Endowment Shock', linewidth=2)
        ax.plot(results["a"], results["DV"][:, 1], label='Low Endowment Shock', linewidth=2)
        ax.set_xlabel('Assets (a)', fontsize=12)
        ax.set_ylabel('Derivative of Value Function (DV)', fontsize=12)
        ax.set_title('Derivative of Value Function', fontsize=13, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        return fig
    
    # Plot 3: Stationary Distribution
    @output
    @render.plot
    def plot_distribution():
        results = model_results.get()
        if results is None:
            return
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(results["a"], results["F3"][:, 0], label='High Endowment Shock', linewidth=2)
        ax.plot(results["a"], results["F3"][:, 1], label='Low Endowment Shock', linewidth=2)
        ax.set_xlabel('Assets (a)', fontsize=12)
        ax.set_ylabel('Distribution Function F(a)', fontsize=12)
        ax.set_title('Stationary Distribution of Assets', fontsize=13, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        return fig
    
    # Summary statistics
    @output
    @render.text
    def summary_stats():
        state = computation_status.get()
        
        # Display "computing" text while model runs
        if state == "computing":
            return "⏳ Computing model... Please wait."
        
        results = model_results.get()
        if results is None:
            return "No model results yet. Click 'Compute Model' to run the model."
        
        summary = f"""=== Model Parameters ===
                    Beta (discount factor): {results['beta']:.5f}
                    Sigma (risk aversion): {results['sigma']:.2f}
                    p0 (transition prob): {results['p0']:.3f}
                    p1 (transition prob): {results['p1']:.3f}
                    Asset price (q*): {results['q_star']:.4f}

                    === Results Summary ===
                    Policy iterations: {results['iter_count']}
                    Asset grid range: [{np.min(results['a']):.2f}, {np.max(results['a']):.2f}]
                    Policy function y range (High): [{np.min(results['y'][:, 0]):.3f}, {np.max(results['y'][:, 0]):.3f}]
                    Policy function y range (Low): [{np.min(results['y'][:, 1]):.3f}, {np.max(results['y'][:, 1]):.3f}]
                    DV range (High): [{np.min(results['DV'][:, 0]):.6f}, {np.max(results['DV'][:, 0]):.6f}]
                    DV range (Low): [{np.min(results['DV'][:, 1]):.6f}, {np.max(results['DV'][:, 1]):.6f}]"""
        
        return summary
# Create and run the app
app = App(app_ui, server)

if __name__ == "__main__":
    app.run()
