# Applied AI Solutions for Business and Technology<br>

## Sharat Chandra Kommineni<br>

**Applied AI for Business Learning Portfolio - Hands-On Projects**<br>
*Seven machine learning projects, from a first pipeline to a spam-detecting neural network.*<br>

---

## Portfolio Map<br>

This portfolio follows one idea: **start simple, measure honestly, then add complexity only when it earns its place.** The diagram below shows how the seven projects build on each other.<br>

```mermaid
flowchart LR
    P1["P1 - ML Review<br/>Housing pipeline"] --> P2["P2 - Classification<br/>Precision / recall / ROC"]
    P2 --> P3["P3 - SVM<br/>Scaling + kernels"]
    P3 --> P4["P4 - Decision Trees<br/>Ensembles by hand"]
    P4 --> P5["P5 - Dimensionality Reduction<br/>PCA / t-SNE"]
    P5 --> P6["P6 - Neural Networks<br/>Keras + callbacks"]
    P6 --> P7["P7 - NLP<br/>Spam classifier"]
```

**Stack:** Python, pandas, NumPy, scikit-learn, TensorFlow/Keras, NLTK, Matplotlib, Seaborn, Graphviz, ipywidgets, Google Colab<br>

---

## Projects Completed

Projects completed in this course:<br>

* Project 1 Chapter 1: Machine Learning Review<br>
* Project 2 Chapter 3: Classification<br>
* Project 3 Chapter 5: Support Vector Machines<br>
* Project 4 Chapter 6: Decision Trees<br>
* Project 5 Chapter 8: Dimensionality Reduction<br>
* Project 6 Chapter 10: Artificial Neural Networks<br>
* Project 7 Chapter 16: Natural Language Processing<br>

---

## Metrics Dashboard

| # | Project | Data | Method | Headline metric |
|---|---------|------|--------|-----------------|
| 1 | ML Review | California Housing (20,640 rows) | Pipeline + tuned Random Forest | Test RMSE about 41.6k |
| 2 | Classification | MNIST (70,000 images) | SGD and Random Forest detectors | RF F1 0.927, ROC-AUC 0.998 |
| 3 | SVM | Wine (178 samples) | Scaled, tuned RBF SVM | 97.8% test accuracy |
| 4 | Decision Trees | Moons (10,000 points) | Grid-searched tree + 1,000-tree vote | 85.95% vs 87.3% |
| 5 | Dimensionality Reduction | MNIST | PCA, t-SNE, LLE, MDS, LDA | SGD about 4.3x faster with PCA |
| 6 | Neural Networks | MNIST | Keras MLP (784-300-100-10) | 97.61% test accuracy |
| 7 | NLP | SMS Spam (5,574 messages) | Logistic baseline + embedding network | 98.39% accuracy, spam F1 0.938 |

---

## Project Deep Dives

### Project 1 - Machine Learning Review<br>

**Goal:** Predict median house values for California districts using a complete end-to-end workflow.<br>
**What I built:** A stratified train/test split on income bands, a single `Pipeline` / `ColumnTransformer` (median imputation, one-hot encoding, scaling, ratio features, K-Means cluster-similarity features), then Linear Regression, Decision Tree, Random Forest and SVR comparisons with grid and randomized search. The final model was saved with `joblib`.<br>
**Key numbers:** Cross-validated RMSE of about 69.8k (Linear Regression), 66.4k (Decision Tree) and 46.9k (Random Forest). After tuning, the test RMSE was about **41.6k** with a 95% confidence interval of roughly 39.6k to 43.8k.<br>
**Design decision:** Stratifying on income category keeps the test set representative, because income is the strongest predictor of price.<br>

### Project 2 - Classification<br>

**Goal:** Build and evaluate detectors for handwritten digits 5 and 3 on MNIST.<br>
**What I built:** `SGDClassifier` detectors judged with 3-fold cross-validation, confusion matrices, precision, recall, F1, precision/recall curves and ROC curves, plus a Random Forest comparison.<br>
**Key numbers:**<br>

| Detector | Precision | Recall | F1 | ROC-AUC |
|----------|-----------|--------|----|---------|
| SGD, digit 5 | 0.837 | 0.651 | 0.733 | 0.960 |
| SGD, digit 3 | 0.911 | 0.655 | 0.762 | 0.960 |
| Random Forest, digit 5 | 0.990 | 0.873 | 0.927 | 0.998 |

**Design decision:** A dummy classifier that never predicts "5" already scores about 91% accuracy, so I judged models on F1 and ROC-AUC. Setting the threshold for 90% precision dropped recall to about 48%, a concrete trade-off.<br>
**Where I would apply it:** Anywhere the positive class is rare, such as fraud or defect detection.<br>

### Project 3 - Support Vector Machines<br>

**Goal:** Identify a wine's cultivator from 13 chemical measurements.<br>
**What I built:** A `LinearSVC`, a default RBF `SVC` and a tuned RBF `SVC` (`RandomizedSearchCV` over `C` and `gamma`), with a visualization comparing actual and predicted classes for the first 20 test samples.<br>
**Key numbers:** Unscaled LinearSVC 91.0%, scaled LinearSVC 97.7%, default SVC 97.0%, tuned SVC 99.3% cross-validation and **97.8% test**.<br>
**Design decision:** The unscaled model would not converge even at 1,000,000 iterations. The fix was a `StandardScaler` inside the pipeline, not more iterations.<br>
**Where I would apply it:** Routing customer emails to departments, or flagging defective products from measurements.<br>

### Project 4 - Decision Trees<br>

**Goal:** Compare one tuned tree against a crowd of weak trees.<br>
**What I built:** A `GridSearchCV`-tuned tree (best depth 6, 17 leaves) plotted with `plot_tree`, then 1,000 trees trained on 100 random samples each and combined by majority vote, with a decision-boundary plot.<br>
**Key numbers:** Single tree **85.95%**, average weak tree about 80.6%, 1,000-tree vote **87.3%**.<br>
**Design decision:** Limiting depth and leaf count is what controls overfitting in a tree.<br>
**Where I would apply it:** Product recommendation and marketing segmentation, and predictive maintenance from sensor readings.<br>

### Project 5 - Dimensionality Reduction<br>

**Goal:** Test whether PCA (95% of variance) always speeds up training.<br>
**Key numbers:**<br>

| Model | Training time | Accuracy |
|-------|---------------|----------|
| Random Forest | 1 min 2 s to 3 min 11 s | 97.05% to 94.88% |
| SGDClassifier | 3 min 24 s to 47.3 s (about 4.3x faster) | 87.4% to 89.59% |

**Visualization comparison (5,000 images to 2D):**<br>

| Method | Time | Result |
|--------|------|--------|
| PCA | 0.56 s | Fast, heavy overlap |
| LDA | 1.6 s | Fast, clusters overlap |
| LLE | 3.8 s | Poor separation |
| t-SNE | about 1 min | Clearest clusters |
| MDS | about 15.5 min | Slow, no better |

**Design decision:** PCA helped the linear model and hurt the tree ensemble, so I now test dimensionality reduction per model instead of assuming it helps.<br>

### Project 6 - Artificial Neural Networks<br>

**Goal:** Train a deep MLP on MNIST with disciplined hyperparameter choices.<br>
**What I built:** A `Sequential` network (Flatten, Dense 300 ReLU, Dense 100 ReLU, Dense 10 softmax), an exponential learning-rate sweep (growth factor 1.005) that led me to train at 0.3, and `EarlyStopping` (patience 20), `ModelCheckpoint` and `TensorBoard` callbacks, plus a network visualization.<br>
**Key numbers:** About 24 epochs of training, with the best saved model scoring **97.61% test accuracy** (loss 0.076).<br>
**Design decision:** Reloading the best checkpoint, not the last epoch, guards against the overfitting visible in the training curves.<br>
**Where I would apply it:** Fraud detection, sales forecasting, customer churn prediction and computer vision.<br>

### Project 7 - Natural Language Processing<br>

**Goal:** Classify SMS messages as ham or spam.<br>
**What I built:** An NLTK preprocessing pipeline, two model families, a confusion matrix, classification report, ROC curve, a table of the first 30 predictions (29 correct), a Graphviz workflow diagram and an interactive ipywidgets spam checker with a live spam-score bar.<br>

```mermaid
flowchart LR
    A["SMS text"] --> B["Lowercase and strip punctuation"]
    B --> C["Tokenize"]
    C --> D["Remove stopwords"]
    D --> E["Lancaster stemming"]
    E --> F["70/30 stratified split"]
    F --> G["Bag-of-Words + Logistic Regression baseline: 97.97%"]
    F --> H["TextVectorization + Embedding + Dense layers: 98.39%"]
    H --> I["Confusion matrix, ROC curve, interactive checker"]
```

**Test set composition** (1,673 messages):<br>

```mermaid
pie title Test set: ham vs spam
    "Ham" : 1449
    "Spam" : 224
```

**Key numbers:** Baseline accuracy 97.97%, neural network accuracy **98.39%**. For spam: precision 0.962, recall 0.915, F1 0.938.<br>
**Design decision:** Because spam is only about 13% of the data, I added a ROC curve, since accuracy alone could hide weak spam detection. I also built the logistic regression baseline first, so I could see that the neural network only improved accuracy by about 0.4 percentage points.<br>

---

## Which Model, When?

My own decision guide, built from what these projects showed:<br>

```mermaid
flowchart TD
    Q{"What kind of data?"}
    Q -->|"Table of numbers"| T{"Must the decision be explainable?"}
    T -->|"Yes"| DT["Decision tree"]
    T -->|"No"| EN["Random Forest or tuned, scaled SVM"]
    Q -->|"Images"| NN["Neural network with early stopping"]
    Q -->|"Text"| TX["Baseline first: Bag-of-Words + Logistic Regression, then embeddings"]
    Q -->|"Hundreds of features"| PC["Test PCA: measure speed and accuracy"]
```

---

## Reflection

### What I learned across all modules<br>

The most important lesson was that a good-looking number can hide a bad model. In Project 2, roughly 95% accuracy sounded excellent until a dummy classifier reached about 91% without learning anything, and that pushed me to rely on precision, recall, F1 and ROC-AUC instead.<br>
Across the other projects the same pattern appeared in different forms: an SVM that needed scaling before it would converge, a forest of weak trees that beat a tuned tree, PCA that sped up one model and slowed another, and a neural network that trained well but needed checkpointing to avoid overfitting.<br>
In the NLP project I learned to build a simple logistic regression baseline first, which showed me exactly how much value the more complex neural network added.<br>

### Skills I developed<br>

* **Data preprocessing:** stratified sampling, imputation, one-hot encoding, feature scaling, feature engineering, and text cleaning with tokenization, stopword removal and stemming.<br>
* **Model tuning:** grid search, randomized search, cross-validation, learning-rate search, early stopping and model checkpointing.<br>
* **Model evaluation:** confusion matrices, precision/recall/F1, ROC curves and AUC, RMSE with confidence intervals, and baseline comparisons.<br>
* **Visualization:** decision boundaries, t-SNE and PCA scatterplots, ROC curves, training curves, TensorBoard, network diagrams, Graphviz workflows and an interactive widget.<br>
* **Applied ML:** translating a business question into a model, a metric and a clear explanation of the result.<br>

### How these projects prepare me for real-world ML tasks<br>

Real machine learning projects are decided by workflow quality: a clean split, a reproducible pipeline, a metric that matches the cost of mistakes and a baseline to beat.<br>
Each project here practiced one of those habits on a realistic business problem, such as pricing, fraud and defect detection, customer routing, predictive maintenance and spam filtering.<br>
I now feel prepared to take a new dataset, choose sensible models, evaluate them honestly and explain the trade-offs to a non-technical audience.<br>

---

## AI Statement

I used **Google Gemini** as a coding assistant and learning aid across these projects, while keeping the testing, interpretation and written analysis my own.<br>
In the classification project, it helped produce the Python implementation and evaluation code for the digit-3 classifier, and in the SVM project it explained concepts and model settings and helped me troubleshoot errors. In the decision tree project, it helped write the visualization code for the tree and the forest decision boundary.<br>
In the dimensionality reduction project, it helped me organize my explanations and clarify PCA versus t-SNE, which I then checked against my notebook's code, timings, accuracy scores and plots. In the neural network project, it helped resolve notebook errors, create the network visualization and fix the TensorBoard cell, and in the NLP project, it helped with the logistic regression baseline, the ROC curve, a few code fixes and concept explanations.<br>
For every project I ran the code, verified the outputs against the expected results, and made the final decisions myself.<br>

---

## Link to the Project Notebooks

All notebooks are in one public Google Drive folder (anyone with the link can view):<br>

* [Link to Project on Google](https://drive.google.com/drive/folders/1KJCagTSy-qDSkHXweJqxQkIkOuzxWPLH?usp=sharing)<br>

---

**Sharat Chandra Kommineni**<br>
*Applied AI Solutions for Business and Technology*<br>
