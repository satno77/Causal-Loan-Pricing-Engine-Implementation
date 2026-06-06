# 📈 Prescriptive Dynamic Pricing Engine (Causal AI)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![EconML](https://img.shields.io/badge/EconML-Double%20Machine%20Learning-orange)
![DoWhy](https://img.shields.io/badge/DoWhy-Causal%20Inference-green)
![XGBoost](https://img.shields.io/badge/XGBoost-Nuisance%20Models-blue)
![Pixi](https://img.shields.io/badge/Pixi-Package%20Manager-yellow)

## 📌 The Business Problem: The Trap of Predictive Machine Learning
In the world of credit and dynamic pricing, standard predictive machine learning models ($E[Y|X]$) often lead businesses off a cliff due to **Omitted Variable Bias**. 

If you train a standard `XGBoost` model on historical loan data to optimize interest rates, the model will notice a glaring pattern: *Customers who received low interest rates (e.g., 5%) rarely defaulted, while customers who received high rates (e.g., 20%) defaulted frequently.* 

A naive predictive model will conclude: *"High interest rates cause defaults. We should lower rates for everyone to minimize risk!"* 

The model completely misses the real-world **Selection Bias**: Loan officers historically gave low rates to wealthy, older customers (low baseline risk) and punished young, over-leveraged customers with high rates. Standard ML learns the bias, not the true causal elasticity of the price. 

## 💡 The Solution: Prescriptive Causal AI
To build a true Dynamic Pricing Engine, we must shift from Predictive ML to **Causal ML** ($E[Y|do(T), X]$). 

This project utilizes a **Double Machine Learning (DML)** architecture to strip away historical bias, calculate the *Individualized Treatment Effect (CATE)* of interest rate changes, and **prescribe the mathematically optimal price** to maximize expected profit.

---

## 📊 Dataset & Causal Engineering
To prove the engine works, I used the famous Kaggle **"Give Me Some Credit"** dataset. However, observational datasets lack ground truth for causal effects. To fix this, I engineered a synthetic experiment:
1. **Injected Confounding:** I mathematically forced a rule where wealthy, older customers received lower interest rates (creating selection bias).
2. **Injected CATE (Ground Truth):** I engineered a true causal effect where default risk increases with the interest rate, but customers with high credit utilization are far more sensitive to rate hikes.

By engineering the hidden truth, I could validate that the Causal Engine successfully saw through the historical bias.

---

## 🏗️ System Architecture
The pipeline is divided into five core steps:

1. **Data Ingestion & Confounder Injection:** Loading real data and applying the selection bias.
2. **Causal Discovery (`DoWhy`):** Mapping the domain knowledge to identify backdoor paths. We explicitly isolate `Income` and `Age` as confounders.
3. **Double Machine Learning (`EconML`):** 
   * **Stage 1:** Train an `XGBoost` model to predict Treatment (Interest Rate) from Confounders, and another to predict Outcome (Default) from Confounders.
   * **Stage 2:** Take the residuals of both models to calculate the pure causal effect of the price, independent of wealth or age.
4. **CATE Estimation:** Outputting the exact sensitivity of every customer to a 1% change in interest rates.
5. **Prescriptive Profit Optimizer:** A simulator that tests various interest rates (10% to 25%) on new customers, calculates Expected Profit, and prescribes the optimal business decision.

---

## 🏆 Business Results: Dynamic Pricing in Action

By passing new customers through the Prescriptive Optimizer, the engine translates causal math into direct Business ROI. 

![Infographic](real_causal_pricing_infographic.png)

### Customer A: Alice (Wealthy, Low Credit Util)
* **The Math:** Alice is highly price-insensitive. A rate hike barely shifts her default risk.
* **The Prescription:** **Offer 25%**. The engine safely maximizes margin, yielding a maximum expected profit of **$1,906**.

### Customer B: Bob (Young, Maxed Credit)
* **The Math:** Bob is highly price-sensitive. If we blindly offer him 25%, his default risk spikes to 77%, causing a massive expected loss of -$7,238. 
* **The Prescription:** **Offer 10%**. The engine realizes that dropping the rate minimizes the default spike, saving the bank over $3,300 in expected losses.

**Standard ML predicts risk. This engine prescribes optimal strategy.**

---

## How to Run the Engine Locally

This project uses **Pixi** for ultra-fast, deterministic dependency management. 

### 1. Prerequisites
Ensure you have [Pixi installed](https://pixi.sh/latest/) on your machine.

    # Windows (PowerShell)
    iwr -useb https://pixi.sh/install.ps1 | iex


### 2. Clone the Repository

    git clone https://github.com/yourusername/causal-pricing-engine.git
    cd causal-pricing-engine


### 3. Setup the Dataset
Download the `cs-training.csv` file from the [Kaggle Give Me Some Credit Competition](https://www.kaggle.com/c/GiveMeSomeCredit/data) and place it directly in the root directory of this project.

### 4. Run the Pipeline
Pixi will automatically download the correct versions of Python, XGBoost, DoWhy, Matplotlib, and EconML in an isolated environment. It will train the Double Machine Learning model, output the terminal results, and **automatically generate the infographic PNG**.

    pixi run python main.py

*(After running, check your folder for `real_causal_pricing_infographic.png`!)*

---

## Challenges Overcome
* **Dependency Clashes:** Early iterations faced breaking changes between `NetworkX` 3.0+ and `pydot` graph parsers inside DoWhy. This was resolved by bypassing text-based DAG parsers and natively passing causal nodes via standard Python lists, dramatically improving execution stability.
* **Ground Truth Validation:** Causal AI's biggest challenge is the fundamental problem of causal inference (you cannot observe both treatments simultaneously). Injecting mathematical ground truth into real-world data allowed for exact Mean Absolute Error (MAE) validation.

## Next Steps & Improvements
* **Non-Linear DML:** Upgrading from `LinearDML` to `CausalForestDML` to capture complex, non-linear price elasticities.
* **FastAPI Deployment:** Wrapping the `step_5_prescriptive_pricing_optimizer` function into a live REST API so front-end applications can request real-time pricing prescriptions during a live loan application flow.
