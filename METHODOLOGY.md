# Mathematical methodology

ModelCore uses three independent estimators implemented directly in [models.py](models.py) with NumPy. scikit-learn supplies split protocols, synthetic smoke-test datasets, evaluation metrics and reference estimators; it is not used to fit the custom models.

## 1. Preprocessing

For each feature, learn the median, mean and population standard deviation from the current training partition only. Replace non-finite values with the training median, and standardize:

$$z_{ij} = \frac{x_{ij} - \mu_j}{s_j}.$$

An entirely missing feature is filled with zero; a zero-variance scale is replaced by 1. No held-out feature or target is used to fit these statistics. Every validation fold repeats this process using its own training rows.

## 2. K-nearest neighbors

For standardized feature vectors, rank training observations using squared Euclidean distance:

$$d^2(\mathbf{x},\mathbf{z}_i) = \sum_{j=1}^{p}(x_j-z_{ij})^2.$$

Square roots are unnecessary for ranking. The model uses stable distance sorting within batches and equal-weight voting. Class probabilities are the empirical fractions of the selected neighbors:

$$\widehat{P}(Y=c\mid\mathbf{x})= \frac{1}{k}\sum_{i\in\mathcal{N}_k(\mathbf{x})}\mathbb{1}(y_i=c).$$

The selected class maximizes this fraction; ties resolve deterministically by sorted class order. For corporate bankruptcy, choose $k$ from 3, 5, 9, 15, 25, 51 using mean average precision over five stratified training folds. The 20% holdout stays separate. Neighbor-vote fractions rank rare bankruptcy cases; calibration is not guaranteed.

## 3. Multivariate ridge regression

Given a centered/scaled feature matrix $X$, coefficient vector $w$ and unpenalized intercept $b$, predict $\widehat{y}=Xw+b$. Optimize:

$$J(w,b)=\frac{1}{2n}\lVert Xw+b-y\rVert_2^2+\frac{\lambda}{2}\lVert w\rVert_2^2.$$

Let $r=Xw+b-y$. The gradients are:

$$\nabla_wJ=\frac{X^Tr}{n}+\lambda w,\quad\frac{\partial J}{\partial b}=\frac{1}{n}\sum_i r_i.$$

L2 regularization discourages large coefficients without penalizing the intercept. The matching scikit-learn Ridge objective uses $\alpha=n\lambda$. Select $\lambda\in\{0.001,0.01,0.1,1\}$ by mean RMSE across four expanding-window validation splits grouped by transaction month. The final three distinct months are reserved as the out-of-time holdout, with no month overlap.

## 4. Binary logistic regression

For default indicator $y_i\in\{0,1\}$, define a linear score $z_i=b+x_i^Tw$ and probability $p_i=\sigma(z_i)=1/(1+e^{-z_i})$. Minimize regularized mean negative log-likelihood:

$$J(w,b)=\frac{1}{n}\sum_{i=1}^n\left[\log(1+e^{z_i})-y_i z_i\right]+\frac{\lambda}{2}\lVert w\rVert_2^2.$$

The derivatives are:

$$\nabla_wJ=\frac{X^T(p-y)}{n}+\lambda w,\quad\frac{\partial J}{\partial b}=\frac{1}{n}\sum_i(p_i-y_i).$$

Use stable NumPy `logaddexp` for softplus and sigmoid, avoiding overflow at extreme logits. For matching scikit-learn logistic regression, set $C=1/(n\lambda)$ and solve using L-BFGS. Choose the penalty on mean held-out-fold log loss (five stratified folds within the training data), then refit on all training rows. In this historical dataset the held-out customers are random, not time-ordered. The operating threshold is fixed at 0.5 for diagnosis; there is no cost-optimized or production decision rule.

### Probability-focused evaluation

- **ROC-AUC** tests ranking/discrimination, distinct from a binary decision threshold.
- **Average precision** evaluates the precision–recall trade-off; the no-skill level is approximately default prevalence.
- **Brier score** averages $(p_i-y_i)^2$, assessing probabilistic error.
- **Log loss** penalizes confidently incorrect probabilities.
- **Calibration curves** compare mean forecast probability with observed frequency by quantile bin.
- **Recall and precision** at the fixed 0.5 threshold show the practical limitations of that illustrative operating point.

## 5. Optimization and testing

For both gradient models, update $\theta_{t+1}=\theta_t-\eta_t\nabla J(\theta_t)$. Armijo backtracking accepts a step only if:

$$J(\theta_t-\eta_t g_t)\leq J(\theta_t)-c\eta_t\lVert g_t\rVert_2^2,\quad c=10^{-4}.$$

Halve the step if the criterion fails, cautiously expand the previous accepted step, and stop on gradient norm tolerance, iteration cap or a stalled line search. The implementation records the objective sequence and final convergence diagnostics.

Numerical tests check both analytic gradients with central finite differences, stable sigmoid and loss evaluation, optimizer descent, exact recovery of a noiseless regression, matched reference prediction/probability parity, deterministic KNN ties, train-only standardization, temporal group separation, out-of-fold coverage and decision-cost calculations.

## 6. Interpretation and boundaries

Parity against a matched scikit-learn model is a correctness test, not a claim of predictive superiority. The dummy models provide predictive baselines (training mean property value, training bankruptcy prevalence, and training default prevalence). The 250-resample bootstrap uses fixed holdout rows and a fixed fitted model, providing descriptive conditional uncertainty; it does not incorporate model-selection uncertainty or temporal/spatial dependence.

These are historical research benchmarks, not current financial forecasts, production credit scores, or a recommendation to approve or deny credit.

## Bankruptcy decision threshold

For each of five stratified training folds, refit preprocessing and KNN using only that fold's training rows, then obtain neighbor-vote scores for the validation rows. Use the pooled out-of-fold scores to choose a threshold minimizing FP + r × FN, where one false alarm costs one hypothetical unit and a missed bankruptcy costs r units. Evaluate r in {1, 5, 10, 20, 50}, with r=20 designated as the illustrative primary scenario before policy evaluation. Ties favor the highest threshold; candidate rules include flagging all and flagging none. Freeze the threshold before scoring the holdout, and report confusion counts, recall, precision, specificity, balanced accuracy and normalized cost against the 0.5, flag-all and flag-none rules. Hyperparameter selection and threshold fitting share training folds; the training OOF cost is not an unbiased estimate of final performance. The earlier holdout has already been inspected and is used retrospectively; external validation and real cost inputs are needed for any deployment claim.
