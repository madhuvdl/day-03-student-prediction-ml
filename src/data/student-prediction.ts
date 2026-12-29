type Student = {
  studyHours: number;
  attendance: number;
  testScore: number;
  result: number;
};

type Features = [number, number, number];

const trainingData: Student[] = [
  { studyHours: 2, attendance: 50, testScore: 35, result: 0 },
  { studyHours: 5, attendance: 80, testScore: 65, result: 1 },
  { studyHours: 1, attendance: 40, testScore: 25, result: 0 },
  { studyHours: 7, attendance: 95, testScore: 90, result: 1 },
  { studyHours: 4, attendance: 75, testScore: 55, result: 1 },
  { studyHours: 2, attendance: 45, testScore: 30, result: 0 },
  { studyHours: 6, attendance: 85, testScore: 75, result: 1 },
  { studyHours: 3, attendance: 55, testScore: 40, result: 0 },
];

const validationData: Student[] = [
  { studyHours: 5, attendance: 85, testScore: 70, result: 1 },
  { studyHours: 1, attendance: 35, testScore: 20, result: 0 },
];

const testingData: Student[] = [
  { studyHours: 8, attendance: 95, testScore: 95, result: 1 },
  { studyHours: 2, attendance: 40, testScore: 25, result: 0 },
];

// Normalize the input features.
function getFeatures(student: Student): Features {
  return [
    student.studyHours / 10,
    student.attendance / 100,
    student.testScore / 100,
  ];
}

// Sigmoid activation function.
function sigmoid(z: number): number {
  return 1 / (1 + Math.exp(-z));
}

// Model parameters.
let weights: Features = [0, 0, 0];
let bias = 0;

const learningRate = 0.1;
const epochs = 1000;

// Make a prediction.
function predictProbability(features: Features): number {
  const z =
    weights[0] * features[0] +
    weights[1] * features[1] +
    weights[2] * features[2] +
    bias;

  return sigmoid(z);
}

// Train the model using gradient descent.
function train(data: Student[]): void {
  for (let epoch = 0; epoch < epochs; epoch++) {
    let gradients: Features = [0, 0, 0];
    let biasGradient = 0;

    for (const student of data) {
      const features = getFeatures(student);

      const prediction = predictProbability(features);

      const error = prediction - student.result;

      for (let i = 0; i < 3; i++) {
        gradients[i] += error * features[i];
      }

      biasGradient += error;
    }

    // Update weights and bias.
    for (let i = 0; i < 3; i++) {
      weights[i] -= (learningRate * gradients[i]) / data.length;
    }

    bias -= (learningRate * biasGradient) / data.length;
  }
}

// Evaluate model performance.
function evaluate(data: Student[], name: string): void {
  let correct = 0;

  console.log(`\n${name}`);

  for (const student of data) {
    const probability = predictProbability(getFeatures(student));

    const prediction = probability >= 0.5 ? 1 : 0;

    if (prediction === student.result) {
      correct++;
    }

    console.log({
      probability: probability.toFixed(3),
      predicted: prediction === 1 ? "PASS" : "FAIL",
      actual: student.result === 1 ? "PASS" : "FAIL",
    });
  }

  const accuracy = (correct / data.length) * 100;

  console.log(`Accuracy: ${accuracy.toFixed(2)}%`);
}

// Step 1: Train.
train(trainingData);

// Step 2: Validate.
evaluate(validationData, "Validation Results");

// Step 3: Final testing.
evaluate(testingData, "Testing Results");

// Step 4: Predict a new student.
const newStudent: Features = [5 / 10, 80 / 100, 65 / 100];

const probability = predictProbability(newStudent);

console.log("\nNew Student Prediction");

console.log("Pass Probability:", (probability * 100).toFixed(2) + "%");

console.log("Predicted Result:", probability >= 0.5 ? "PASS" : "FAIL");
