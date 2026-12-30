import { generateSyntheticStudents } from "./data/synthetic.js";
import { splitDatasetStratified } from "./data/split.js";
import type { StudentRecord } from "./data/students.js";
import { trainModel } from "./ml/train.js";
import { predict as predictOutcome } from "./ml/logisticRegression.js";
import { predictStudents } from "./ml/predict.js";
import {
  evaluatePredictions,
  type EvaluationResult,
} from "./evaluation/metrics.js";

const students = generateSyntheticStudents(200, 2026);
const dataset = splitDatasetStratified(students, 42);

function classDistribution(records: StudentRecord[]): string {
  const pass = records.filter((record) => record.passed === 1).length;
  const fail = records.length - pass;

  return `PASS=${pass}, FAIL=${fail}`;
}

console.log("Synthetic dataset:", students.length);
console.log(
  `Training: ${dataset.training.length} (${classDistribution(dataset.training)})`,
);
console.log(
  `Validation: ${dataset.validation.length} (${classDistribution(dataset.validation)})`,
);
console.log(
  `Testing: ${dataset.testing.length} (${classDistribution(dataset.testing)})`,
);

console.log("\nTraining model...");

const trainingResult = trainModel(dataset.training, {
  epochs: 1000,
  learningRate: 0.1,
});

console.log("\nTraining completed!");

console.log("Learned weights:");
console.log(trainingResult.weights);

console.log("Final training loss:", trainingResult.finalLoss.toFixed(6));

console.log("Initial training loss:", trainingResult.lossHistory[0].toFixed(6));

function printEvaluation(name: string, evaluation: EvaluationResult): void {
  console.log(`\n${name} evaluation:`);
  console.log("Loss:", evaluation.loss.toFixed(6));
  console.log("Accuracy:", `${(evaluation.accuracy * 100).toFixed(2)}%`);
  console.log("Precision:", `${(evaluation.precision * 100).toFixed(2)}%`);
  console.log("Recall:", `${(evaluation.recall * 100).toFixed(2)}%`);
  console.log("F1 score:", evaluation.f1Score.toFixed(4));

  for (const prediction of evaluation.predictions.slice(0, 10)) {
    const { studyHours, attendance, practiceScore } = prediction.student;
    const actual = prediction.student.passed === 1 ? "PASS" : "FAIL";

    console.log(
      [
        `Student [hours=${studyHours}, attendance=${attendance}%, practice=${practiceScore}]`,
        `actual=${actual}`,
        `predicted=${prediction.result.toUpperCase()}`,
        `pass=${prediction.percentage.toFixed(2)}%`,
        `fail=${(100 - prediction.percentage).toFixed(2)}%`,
        `correct=${prediction.correct ? "yes" : "no"}`,
      ].join(" | "),
    );
  }

  const matrix = evaluation.confusionMatrix;
  console.log("Confusion matrix (actual rows, predicted columns):");
  console.log(`                 Predicted FAIL  Predicted PASS`);
  console.log(
    `Actual FAIL      ${matrix.trueNegative}                ${matrix.falsePositive}`,
  );
  console.log(
    `Actual PASS      ${matrix.falseNegative}                ${matrix.truePositive}`,
  );
}

const trainingEvaluation = evaluatePredictions(
  predictStudents(dataset.training, trainingResult.weights),
);
const validationEvaluation = evaluatePredictions(
  predictStudents(dataset.validation, trainingResult.weights),
);
const testingEvaluation = evaluatePredictions(
  predictStudents(dataset.testing, trainingResult.weights),
);

printEvaluation("Training", trainingEvaluation);
printEvaluation("Validation", validationEvaluation);
printEvaluation("Testing", testingEvaluation);

console.log("\nLoss comparison:");
console.log(
  `Training: ${trainingEvaluation.loss.toFixed(6)} | ` +
    `Validation: ${validationEvaluation.loss.toFixed(6)} | ` +
    `Testing: ${testingEvaluation.loss.toFixed(6)}`,
);

const newStudent = {
  studyHours: 5,
  attendance: 80,
  practiceScore: 65,
};
const newStudentPrediction = predictOutcome(
  newStudent,
  trainingResult.weights,
);

console.log("\nNew student prediction:");
console.log(
  [
    `Student [hours=${newStudent.studyHours}, attendance=${newStudent.attendance}%, practice=${newStudent.practiceScore}]`,
    `predicted=${newStudentPrediction.result.toUpperCase()}`,
    `pass=${newStudentPrediction.percentage.toFixed(2)}%`,
    `fail=${(100 - newStudentPrediction.percentage).toFixed(2)}%`,
  ].join(" | "),
);

console.log("\nData split responsibilities:");
console.log("Training: used for weight and bias updates.");
console.log("Validation: used to assess choices without parameter updates.");
console.log("Testing: used once for final generalization assessment.");

console.log("\nMetric explanations:");
console.log("Loss: average binary cross-entropy; lower is better.");
console.log("Accuracy: share of all predictions that are correct.");
console.log("Precision: share of predicted PASS records that actually passed.");
console.log("Recall: share of actual PASS records correctly predicted as PASS.");
console.log("F1: balance of precision and recall; 1 is best.");
console.log("TP/TN: correct PASS/FAIL predictions; FP/FN: incorrect classifications.");
