# Model Card

For additional information see the Model Card paper: https://arxiv.org/pdf/1810.03993.pdf

## Model Details
This model is a binary classification model developed using the
RandomForestClassifier algorithm from scikit-learn. It predicts
whether an individual's annual income exceeds $50,000 based on
demographic, educational, and employment-related characteristics
from publicly available U.S. Census Bureau data.

The model consists of 100 decision trees and uses a random state
of 42 for reproducibility. Categorical features are transformed
using one-hot encoding, and the target variable is converted
into binary labels using LabelBinarizer.

The model was developed using Python 3.10 and scikit-learn 1.5.1.

## Intended Use
This model is intended for educational and research purposes to
demonstrate the development, evaluation, and deployment of a machine
learning classification pipeline. It can be used to explore
relationships between socioeconomic characteristics and income
levels within the Census dataset.

The model is not intended for use in employment screening, lending,
insurance underwriting, or other high-stakes decisions that could
affect an individual's economic opportunities.

## Training Data
The model was trained using the Adult Census Income dataset,
which contains 32,561 observations, 14 predictive features, and
one target variable representing annual income.

The dataset was split into training and testing subsets using
an 80/20 stratified split with a random state of 42. The training
dataset contains 26,048 observations.

The predictive features consist of six numerical and eight
categorical variables. Missing values represented by question
marks were retained as a separate category. Categorical features
were transformed using one-hot encoding fitted exclusively on
the training dataset.

## Evaluation Data
The model was evaluated using a held-out test dataset containing
6,513 observations, representing 20% of the original dataset.
Stratified sampling preserved the original distribution of the
target variable, with approximately 75.92% of individuals earning
$50,000 or less and 24.08% earning more than $50,000 annually.

The test dataset was processed using the encoders fitted on the
training dataset to prevent data leakage. Model performance was
also evaluated across 101 distinct data slices spanning all eight
categorical features to identify variations in predictive
performance across subgroups.

## Metrics
The model was evaluated using precision, recall, and F1-score,
with annual income exceeding $50,000 designated as the positive
class.

The model achieved the following results on the held-out test dataset:

- Precision: 0.7353 (73.53%)
- Recall: 0.6378 (63.78%)
- F1-score: 0.6831 (68.31%)

Precision measures the proportion of positive predictions that
were correct. Recall measures the proportion of actual positive
observations that were correctly identified. The F1-score is
the harmonic mean of precision and recall.

These metrics were selected because the dataset exhibits class
imbalance, which can make accuracy alone misleading.

Performance metrics for individual categorical slices are
available in slice_output.txt.

## Ethical Considerations
The dataset contains sensitive demographic attributes, including
race, sex, age, and native country. Historical socioeconomic
disparities reflected in the training data may influence the
model's predictions and contribute to differences in performance
across demographic groups.

Although performance was evaluated across categorical data slices,
this evaluation alone does not establish that the model is fair
or free from bias.

Any application beyond educational purposes would require
additional fairness assessments, careful consideration of
sensitive attributes, and evaluation of the potential consequences
of incorrect predictions.

## Caveats and Recommendations
The model was trained on historical Census data, which may not
accurately represent current economic conditions or income
distributions.

Performance varies across categorical slices. Some subgroups
contain very few observations, making their evaluation metrics
less reliable. Class imbalance may also contribute to lower
recall for individuals earning more than $50,000 annually.

Future improvements could include hyperparameter tuning,
cross-validation, additional training data, and evaluation
using more recent Census data.