# Student Prediction with Machine Learning

This TypeScript learning project predicts whether a student will **pass or fail** from three input features:

- study hours;
- attendance percentage;
- practice test score.

The implementation uses **logistic regression**, a supervised-learning classification model. It is small enough to read line by line while still demonstrating a complete machine-learning workflow: data preparation, dataset splitting, normalization, training, prediction, loss measurement, and evaluation.

## Learning Goals

After working through this project, you should be able to:

1. Explain supervised, unsupervised, and reinforcement learning.
2. Identify features, labels, and a dataset.
3. Split data into training, validation, and testing sets.
4. Normalize numerical input features.
5. Explain weighted sums, bias, sigmoid activation, probabilities, and thresholds.
6. Train logistic regression with gradient descent.
7. Describe epochs, batches, iterations, overfitting, and underfitting.
8. Evaluate predictions on unseen records.
9. Connect logistic regression to the basic ideas behind an artificial neuron.

## Project Structure

```text
src/
|-- data/
|   |-- students.ts          # Student dataset and record type
|   |-- synthetic.ts         # Reproducible larger synthetic dataset
|   `-- split.ts             # Random and stratified dataset splitting
|-- ml/
|   |-- logisticRegression.ts # Normalization, weighted sum, sigmoid, prediction
|   |-- train.ts              # Gradient descent and binary cross-entropy
|   `-- predict.ts            # Prediction helpers for single/multiple students
|-- evaluation/
|   `-- metrics.ts            # Loss, accuracy, and confusion matrix
|-- tests/
|   `-- model.test.ts         # Model and evaluation tests
`-- index.ts                  # Runs the dataset split and training workflow
```

## Prerequisites

- Node.js
- npm
- Basic TypeScript knowledge
- Basic algebra and familiarity with averages and percentages

Install the existing dependencies:

```bash
npm install
```

## Run the Project

Train the model with the included dataset:

```bash
npm run dev
```

Run automated tests:

```bash
npm test
```

Run tests in watch mode:

```bash
npm run test:watch
```

## The Dataset

Each record in `src/data/students.ts` has this shape:

```ts
interface StudentRecord {
  studyHours: number;
  attendance: number;
  practiceScore: number;
  passed: 0 | 1;
}
```

The three inputs are the **features**:

| Feature | Meaning | Current scale |
| --- | --- | --- |
| `studyHours` | Time spent studying | 0-10 |
| `attendance` | Attendance percentage | 0-100 |
| `practiceScore` | Practice exam score | 0-100 |

The output is the **label**:

- `1` means the student passed.
- `0` means the student failed.

A dataset can be represented as input-output pairs:

$$
D = \{(x_1, y_1), (x_2, y_2), \ldots, (x_n, y_n)\}
$$

Here, $x_i$ contains a student's features and $y_i$ contains the known result.

## Machine-Learning Types

### Supervised Learning

The model learns from labelled examples. Every training record contains both the inputs and the correct result.

Example:

```text
Study hours + attendance + practice score -> known Pass/Fail label
```

This project is supervised learning because `passed` is already known during training.

### Unsupervised Learning

The model receives unlabelled data and discovers patterns or groups without known answers.

Example:

```text
Group students into similar learning-behaviour clusters.
```

This is useful for customer segmentation, document grouping, and anomaly detection.

### Reinforcement Learning

An agent learns through interaction with an environment by receiving rewards or penalties.

The main components are:

1. **Agent**: the learner or decision-maker.
2. **Environment**: the system in which the agent acts.
3. **State**: the current situation.
4. **Action**: a choice available to the agent.
5. **Reward**: feedback about that action.

Example:

```text
Observe state -> choose action -> receive reward -> update strategy -> repeat
```

## Dataset Splitting

`src/data/split.ts` shuffles the records with a seeded random generator and divides them into:

| Split | Approximate share | Purpose |
| --- | ---: | --- |
| Training | 70% | Learns weights and bias |
| Validation | 15% | Tunes choices during development |
| Testing | 15% | Estimates final performance on unseen data |

The included dataset has 20 records, so the current split contains:

- 14 training records;
- 3 validation records;
- 3 testing records.

The executable now uses `generateSyntheticStudents(200, 2026)` for a larger,
balanced educational example. `splitDatasetStratified` preserves the PASS/FAIL
distribution while creating 140 training, 30 validation, and 30 testing records.

The default seed is `42`. A seed makes the shuffle reproducible: the same records and seed produce the same split.

```ts
const dataset = splitDataset(students, 42);
```

Do not tune the model repeatedly against the testing data. If test results guide development decisions, the test set gradually becomes a second validation set.

## Prediction Pipeline

The model in `src/ml/logisticRegression.ts` follows this sequence:

```text
Raw student features
        |
        v
Normalize to comparable scales
        |
        v
Multiply each feature by its weight and add bias
        |
        v
Apply sigmoid to produce a probability
        |
        v
Compare probability with the threshold
        |
        v
Pass or Fail
```

### 1. Normalize Features

Different features have different scales. Normalization brings them into a comparable range:

```ts
studyHours: features.studyHours / 10
attendance: features.attendance / 100
practiceScore: features.practiceScore / 100
```

This is not statistical mean/standard-deviation normalization; it is fixed-scale normalization based on the expected input ranges.

### 2. Calculate the Weighted Score

For normalized inputs:

$$
z = w_1x_1 + w_2x_2 + w_3x_3 + b
$$

Where:

- $x$ is an input feature;
- $w$ is the learned weight or importance of that feature;
- $b$ is the bias;
- $z$ is the weighted score.

In the implementation:

```ts
score =
  features.studyHours * weights.studyHours +
  features.attendance * weights.attendance +
  features.practiceScore * weights.practiceScore +
  weights.bias;
```

### 3. Apply Sigmoid

Sigmoid converts the weighted score into a value between 0 and 1:

$$
\sigma(z) = \frac{1}{1 + e^{-z}}
$$

The result is interpreted as the estimated probability that the student passes.

### 4. Apply a Classification Threshold

The default threshold is `0.5`.

```text
probability >= 0.5 -> Pass
probability <  0.5 -> Fail
```

The returned prediction contains:

- the decimal probability;
- the probability as a percentage;
- the final `Pass` or `Fail` label.

## How Training Works

`src/ml/train.ts` trains the model with batch gradient descent.

### Initial State

All weights and the bias begin at zero.

### Epoch

An epoch is one complete pass through the training data. This project uses `1000` epochs by default.

For each epoch:

1. Predict a pass probability for every training record.
2. Calculate the prediction error: `probability - actual label`.
3. Multiply each error by the corresponding input feature to obtain gradients.
4. Average the gradients across the training records.
5. Update weights and bias.
6. Calculate and store the new loss.

### Gradient-Descent Update

$$
w_{\text{new}} = w_{\text{old}} - \eta \frac{\partial L}{\partial w}
$$

Where:

- $w$ is a weight;
- $\eta$ is the learning rate;
- $\frac{\partial L}{\partial w}$ is the loss gradient for that weight.

The default learning rate is `0.1`.

### Binary Cross-Entropy Loss

For a binary classification problem, the code uses:

$$
L(y, p) = -\left[y\log(p) + (1-y)\log(1-p)\right]
$$

Where:

- $y$ is the actual label (`0` or `1`);
- $p$ is the predicted pass probability.

The epoch loss is the average loss across all training records. A decreasing loss generally means that the model is fitting the training examples better.

## Epochs, Batches, and Iterations

These terms are related but different:

- **Epoch**: one complete pass through the training dataset.
- **Batch**: a subset of records processed together.
- **Iteration**: one parameter-update step for one batch.

For 100 records and a batch size of 10:

$$
\text{iterations per epoch} = \frac{100}{10} = 10
$$

For 5 epochs:

$$
\text{total iterations} = 10 \times 5 = 50
$$

The current trainer processes the full training set for each update, so it uses **full-batch gradient descent**. Its number of parameter updates equals its number of epochs.

## Underfitting and Overfitting

### Underfitting

The model does not learn enough of the underlying pattern.

Signs:

- poor training performance;
- poor validation and testing performance;
- predictions that ignore important differences between students.

Possible improvements include better features, a more capable model, more training, or a different learning rate.

### Overfitting

The model memorizes training examples instead of learning patterns that transfer.

Signs:

- excellent training performance;
- much weaker validation or testing performance.

Possible responses include reducing model complexity, collecting more data, regularization, or stopping training earlier.

### A Good Model

A good model:

- learns meaningful patterns;
- performs well on validation data;
- performs well on testing data;
- does not merely memorize;
- generalizes to previously unseen students.

## Current Execution Flow

`src/index.ts` currently:

1. imports the 20 student records;
2. splits them using seed `42`;
3. trains logistic regression for 1,000 epochs at learning rate `0.1`;
4. prints the split sizes;
5. prints the learned weights;
6. prints the final and initial training loss.

It then evaluates validation and testing records without changing the trained
weights, prints losses, accuracy, confusion matrices, actual versus predicted
results, PASS/FAIL probabilities, and a prediction for one new student.

## Hands-On Assignments

Use these exercises to turn the theory into working code.

### Assignment 1: Read and Trace the Pipeline

Without changing the code:

1. Follow one record through normalization.
2. Calculate its weighted score manually using the printed trained weights.
3. Apply sigmoid.
4. Compare the probability with `0.5`.
5. Compare your result with the model's prediction.

### Assignment 2: Review Prediction Support

Review `src/ml/predict.ts`.

It provides:

- accept a `StudentRecord`;
- predict using the supplied weights;
- return the model prediction;
- support predicting multiple records;
- keep data and model logic separate.

### Assignment 3: Review Evaluation Metrics

Review `src/evaluation/metrics.ts`.

The current metrics calculate:

- accuracy;
- precision;
- recall;
- F1 score;
- confusion matrix values: TP, TN, FP, and FN.

Suggested definitions:

$$
\text{accuracy} = \frac{TP + TN}{TP + TN + FP + FN}
$$

$$
\text{precision} = \frac{TP}{TP + FP}
$$

$$
\text{recall} = \frac{TP}{TP + FN}
$$

$$
F1 = \frac{2 \times \text{precision} \times \text{recall}}
{\text{precision} + \text{recall}}
$$

### Assignment 4: Evaluate Validation and Test Sets

Update `src/index.ts` to:

1. evaluate training performance;
2. evaluate validation performance;
3. evaluate testing performance exactly once at the end;
4. print the evaluation results clearly.

Compare training and validation results to discuss whether the model is underfitting or overfitting.

### Assignment 5: Extend Automated Tests

Review and extend `src/tests/model.test.ts`.

Add focused tests for:

- normalization;
- weighted-score calculation;
- sigmoid behavior for zero, large positive, and large negative inputs;
- threshold classification;
- invalid split sizes;
- empty training data;
- invalid epochs or learning rates;
- decreasing training loss;
- deterministic dataset splitting.

### Assignment 6: Tune the Model

Run controlled experiments by changing:

- the number of epochs;
- the learning rate;
- the decision threshold;
- the dataset split seed.

Record observations in a table. Use validation data for tuning and keep testing data for the final check.

### Assignment 7: Explain Logistic Regression as a Neuron

Compare the project with the single-neuron model from the learning notes:

| Neuron concept | Logistic-regression implementation |
| --- | --- |
| Input | `studyHours`, `attendance`, `practiceScore` |
| Weights | Importance of each feature |
| Bias | Additional score adjustment |
| Weighted sum | `calculateWeightedScore` |
| Activation | `sigmoid` |
| Prediction | `Pass` or `Fail` |
| Loss | Binary cross-entropy |
| Improvement | Gradient descent |

## Connection to Neural Networks

A neural network uses layers of artificial neurons. A neuron performs:

1. weighted input calculation;
2. bias addition;
3. activation;
4. output.

For one neuron:

$$
z = (w_1 \times x_1) + (w_2 \times x_2) + b
$$

Common activation functions have different purposes:

- **Sigmoid**: binary probability in the output layer.
- **ReLU**: common in hidden layers.
- **Softmax**: probabilities across multiple classes.

During training:

```text
Input
  -> weights and bias
  -> activation
  -> prediction
  -> loss
  -> backpropagation
  -> gradient descent
  -> updated weights
  -> repeat
```

This project computes the gradients directly for logistic regression. Larger neural networks use backpropagation to calculate gradients through multiple connected layers.

## Study Checklist

- [ ] Explain the difference between features and labels.
- [ ] Explain why normalization is useful.
- [ ] Trace one record through the prediction pipeline.
- [ ] Explain sigmoid and its output range.
- [ ] Explain why `0.5` is a probability threshold rather than a loss value.
- [ ] Describe training, validation, and testing data.
- [ ] Explain an epoch and an iteration.
- [ ] Distinguish overfitting from underfitting.
- [ ] Explain binary cross-entropy.
- [ ] Explain the direction of a gradient-descent update.
- [ ] Implement prediction helpers.
- [ ] Implement evaluation metrics.
- [ ] Add and run automated tests.

## Key Takeaways

- Supervised learning learns from features paired with known labels.
- Features are the model's inputs; labels are the expected outputs.
- Training data teaches the model, validation data helps tune it, and testing data checks final generalization.
- Logistic regression calculates a weighted score and uses sigmoid to produce a probability.
- Gradient descent repeatedly updates parameters to reduce loss.
- A low training loss alone is not proof of a good model.
- The goal is reliable performance on previously unseen data.
