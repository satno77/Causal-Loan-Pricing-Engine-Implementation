import numpy as np
import pandas as pd
import warnings
import matplotlib.pyplot as plt

# this is all for causal AI libraries
from dowhy import CausalModel
from econml.dml import LinearDML
from xgboost import XGBRegressor, XGBClassifier

warnings.filterwarnings('ignore')

class CausalPricingEngine:
    def __init__(self, data_path="cs-training.csv"):
        self.data_path = data_path
        self.df = None
        self.causal_model = None
        self.estimand = None
        self.dml_estimator = None
        self.baseline_model = None 

    def step_1_real_data_injection(self):
        print("Loading real Kaggle dataset...")
        df = pd.read_csv(self.data_path)
        
        df = df.rename(columns={'age': 'Age', 'MonthlyIncome': 'Income', 'RevolvingUtilizationOfUnsecuredLines': 'Credit_Utilization'})
        df['Income'] = df['Income'].fillna(df['Income'].median()).clip(upper=250000)
        df['Credit_Utilization'] = df['Credit_Utilization'].clip(upper=2.0)
        
        n = len(df)
        # We inject selection bias data
        interest_rate = 24 - (0.0001 * df['Income']) - (0.08 * df['Age']) + np.random.normal(0, 1.5, n)
        df['Interest_Rate'] = interest_rate.clip(4.0, 25.0) 
        
        # True Causal Effect
        df['True_CATE'] = 0.01 + 0.02 * df['Credit_Utilization']
        
        # Synthetic Outcome
        baseline_risk = 0.3 - (0.00001 * df['Income']) - (0.002 * df['Age']) + (0.1 * df['Credit_Utilization'])
        prob_default = np.clip(baseline_risk + (df['True_CATE'] * df['Interest_Rate']), 0.01, 0.99)
        df['Default'] = np.random.binomial(1, prob_default)
        
        self.df = df[['Age', 'Income', 'Credit_Utilization', 'Interest_Rate', 'Default', 'True_CATE']]
        return self.df

    def step_2_causal_framing(self):
        print("Formulating Causal Graph...")
        self.causal_model = CausalModel(
            data=self.df, treatment='Interest_Rate', outcome='Default',
            common_causes=['Income', 'Age'], effect_modifiers=['Credit_Utilization']
        )
        self.estimand = self.causal_model.identify_effect(proceed_when_unidentifiable=True)

    def step_3_double_machine_learning(self):
        print("Training Double Machine Learning Estimator...")
        model_t = XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.1, n_jobs=-1)
        model_y = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, n_jobs=-1)
        
        self.dml_estimator = LinearDML(model_y=model_y, model_t=model_t, discrete_outcome=True, linear_first_stages=False, cv=3)
        self.dml_estimator.fit(Y=self.df['Default'], T=self.df['Interest_Rate'], X=self.df[['Income', 'Age', 'Credit_Utilization']], W=None)

    def step_4_business_output(self):
        X = self.df[['Income', 'Age', 'Credit_Utilization']]
        self.df['Estimated_CATE'] = self.dml_estimator.effect(X)
        self.df['Default_Drop_per_1pct_Cut (%)'] = self.df['Estimated_CATE'] * 100
        return self.df[['Income', 'Age', 'Credit_Utilization', 'Interest_Rate', 'Estimated_CATE', 'Default_Drop_per_1pct_Cut (%)', 'True_CATE']].copy()

    def step_5_prescriptive_pricing_optimizer(self, loan_amount=10000):
        """
        Takes brand new customers and simulates different interest rate offers 
        to find the optimal price that maximizes Expected Profit.
        """
        print("\n--- Building Prescriptive Profit Optimizer ---")
        
        # Causal Math to Isolate the "Baseline Risk" (Risk independent of the Interest Rate)
        # Because predictive models are biased, we mathematically extract the pure baseline: Baseline Risk = Actual Default - (CATE * Actual Interest Rate)
        causal_baseline = self.df['Default'] - (self.df['Estimated_CATE'] * self.df['Interest_Rate'])
        
        # Train a quick regressor to predict this pure baseline for NEW customers
        self.baseline_model = XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.1, n_jobs=-1)
        self.baseline_model.fit(self.df[['Income', 'Age', 'Credit_Utilization']], causal_baseline)
        
        # 2. Define Brand New Customers
        new_customers = pd.DataFrame({
            'Customer_Profile': ['Alice (Wealthy, Low Util)', 'Bob (Young, High Util)', 'Charlie (Average)'],
            'Income': [95000, 28000, 55000],
            'Age': [50, 26, 40],
            'Credit_Utilization': [0.10, 0.90, 0.40]
        })
        X_new = new_customers[['Income', 'Age', 'Credit_Utilization']]
        
        # 3. Predict their Price Sensitivity (CATE) and Baseline Risk
        new_customers['CATE'] = self.dml_estimator.effect(X_new)
        new_customers['Baseline_Risk'] = self.baseline_model.predict(X_new)
        
        # 4. Simulate offering different Interest Rates to maximize Expected Profit
        rates_to_test = [10.0, 15.0, 20.0, 25.0]
        results = []
        
        for _, row in new_customers.iterrows():
            for rate in rates_to_test:
                # What will the default prob be exactly at THIS rate? This one is causal prediction
                prob_default = row['Baseline_Risk'] + (row['CATE'] * rate)
                prob_default = np.clip(prob_default, 0.01, 0.99) # Keep valid bounds
                
                # Financial Math
                interest_revenue = loan_amount * (rate / 100)
                expected_revenue = interest_revenue * (1 - prob_default)
                expected_loss = loan_amount * prob_default
                expected_profit = expected_revenue - expected_loss
                
                results.append({
                    'Customer': row['Customer_Profile'],
                    'Offered_Rate (%)': rate,
                    'Default_Risk (%)': round(prob_default * 100, 2),
                    'Expected_Profit ($)': round(expected_profit, 2)
                })
                
        scenario_df = pd.DataFrame(results)
        
        # Find the mathematical Optimal Rate for each customer
        optimal_rates = scenario_df.loc[scenario_df.groupby('Customer')['Expected_Profit ($)'].idxmax()]
        
        return scenario_df, optimal_rates

    import matplotlib.pyplot as plt

def generate_real_infographic(scenario_df):
    print("\nGenerating LinkedIn Infographic with Real Data...")
    

    plt.style.use('seaborn-v0_8-darkgrid')
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    fig.patch.set_facecolor('#f8f9fa')
    ax.set_facecolor('#ffffff')

    # Extract data for Alice and Bob
    alice_data = scenario_df[scenario_df['Customer'] == 'Alice (Wealthy, Low Util)']
    bob_data = scenario_df[scenario_df['Customer'] == 'Bob (Young, High Util)']


    ax.plot(alice_data['Offered_Rate (%)'], alice_data['Expected_Profit ($)'], 
            marker='o', markersize=8, linewidth=3, color='#2ca02c', label='Alice (Wealthy, Low Risk)')
    
    ax.plot(bob_data['Offered_Rate (%)'], bob_data['Expected_Profit ($)'], 
            marker='o', markersize=8, linewidth=3, color='#d62728', label='Bob (Young, Maxed Credit)')


    alice_opt = alice_data.loc[alice_data['Expected_Profit ($)'].idxmax()]
    bob_opt = bob_data.loc[bob_data['Expected_Profit ($)'].idxmax()]


    ax.plot(alice_opt['Offered_Rate (%)'], alice_opt['Expected_Profit ($)'], 
            marker='*', markersize=20, color='#ff7f0e', markeredgecolor='black')
    
    ax.plot(bob_opt['Offered_Rate (%)'], bob_opt['Expected_Profit ($)'], 
            marker='*', markersize=20, color='#ff7f0e', markeredgecolor='black', label='Prescribed Optimal Price')


    ax.axhline(0, color='black', linewidth=1.5, linestyle='--')

                
    ax.set_title("Causal AI vs Standard ML: Dynamic Prescriptive Pricing", fontsize=18, fontweight='bold', pad=20)
    ax.set_xlabel("Offered Interest Rate (%)", fontsize=14, fontweight='bold')
    ax.set_ylabel("Expected Profit ($) per $10,000 Loan", fontsize=14, fontweight='bold')
    ax.tick_params(axis='both', labelsize=12)

               
    ax.annotate("Alice is insensitive to rates.\nEngine maximizes margin.", 
                xy=(alice_opt['Offered_Rate (%)'], alice_opt['Expected_Profit ($)']),
                xytext=(-150, -40), textcoords='offset points',
                fontsize=11, color='#2ca02c', bbox=dict(facecolor='white', alpha=0.9, edgecolor='#2ca02c'),
                arrowprops=dict(arrowstyle="->", color='#2ca02c', lw=1.5))

    ax.annotate("Bob is highly price-sensitive.\nEngine cuts rate to prevent default.", 
                xy=(bob_opt['Offered_Rate (%)'], bob_opt['Expected_Profit ($)']),
                xytext=(20, 40), textcoords='offset points',
                fontsize=11, color='#d62728', bbox=dict(facecolor='white', alpha=0.9, edgecolor='#d62728'),
                arrowprops=dict(arrowstyle="->", color='#d62728', lw=1.5))

    ax.legend(fontsize=12, loc='lower left', frameon=True, shadow=True)
    plt.figtext(0.85, 0.02, "Powered by DoWhy & EconML (Double Machine Learning)", 
                ha="right", fontsize=10, fontstyle="italic", color="gray")

    plt.tight_layout()
    plt.savefig('real_causal_pricing_infographic.png', bbox_inches='tight')
    print("✅ Infographic successfully saved as 'real_causal_pricing_infographic.png'")

if __name__ == "__main__":
    engine = CausalPricingEngine(data_path="cs-training.csv")
    engine.step_1_real_data_injection()
    engine.step_2_causal_framing()
    engine.step_3_double_machine_learning()
    engine.step_4_business_output()
    

    all_scenarios, optimal_decisions = engine.step_5_prescriptive_pricing_optimizer(loan_amount=10000)
    
    print("\nDynamic Pricing Simulation ($10,000 Loan) ")
    print(all_scenarios.to_string(index=False))
    

    print("FINAL PRESCRIPTIVE DECISION (MAXIMIZED EXPECTED PROFIT)") #HURAAAAAAAAAAAAAAHH
    print(optimal_decisions[['Customer', 'Offered_Rate (%)', 'Expected_Profit ($)']].to_string(index=False))
    generate_real_infographic(all_scenarios)