import type { StudentPrediction } from "../ml/predict.js";

export interface ConfusionMatrix {
  truePositive: number;
  trueNegative: number;
  falsePositive: number;
  falseNegative: number;
}

export interface EvaluationResult {
  loss: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1Score: number;
  confusionMatrix: ConfusionMatrix;
  predictions: StudentPrediction[];
}

function binaryCrossEntropy(
  actual: 0 | 1,
  probability: number,
): number {
  const epsilon = 1e-15;
  const safeProbability = Math.min(
    1 - epsilon,
    Math.max(epsilon, probability),
  );

  return -(
    actual * Math.log(safeProbability) +
    (1 - actual) * Math.log(1 - safeProbability)
  );
}

export function calculateAverageLoss(
  predictions: StudentPrediction[],
): number {
  if (predictions.length === 0) {
    throw new Error("Cannot calculate loss for an empty dataset.");
  }

  const totalLoss = predictions.reduce(
    (sum, prediction) =>
      sum +
      binaryCrossEntropy(
        prediction.student.passed,
        prediction.probability,
      ),
    0,
  );

  return totalLoss / predictions.length;
}

export function calculateConfusionMatrix(
  predictions: StudentPrediction[],
): ConfusionMatrix {
  return predictions.reduce<ConfusionMatrix>(
    (matrix, prediction) => {
      if (
        prediction.student.passed === 1 &&
        prediction.predicted === 1
      ) {
        matrix.truePositive++;
      } else if (
        prediction.student.passed === 0 &&
        prediction.predicted === 0
      ) {
        matrix.trueNegative++;
      } else if (
        prediction.student.passed === 0 &&
        prediction.predicted === 1
      ) {
        matrix.falsePositive++;
      } else {
        matrix.falseNegative++;
      }

      return matrix;
    },
    {
      truePositive: 0,
      trueNegative: 0,
      falsePositive: 0,
      falseNegative: 0,
    },
  );
}

export function calculateClassificationMetrics(
  confusionMatrix: ConfusionMatrix,
): Pick<EvaluationResult, "accuracy" | "precision" | "recall" | "f1Score"> {
  const { truePositive, trueNegative, falsePositive, falseNegative } =
    confusionMatrix;
  const total =
    truePositive + trueNegative + falsePositive + falseNegative;
  const accuracy = total === 0 ? 0 : (truePositive + trueNegative) / total;
  const precision =
    truePositive + falsePositive === 0
      ? 0
      : truePositive / (truePositive + falsePositive);
  const recall =
    truePositive + falseNegative === 0
      ? 0
      : truePositive / (truePositive + falseNegative);
  const f1Score =
    precision + recall === 0
      ? 0
      : (2 * precision * recall) / (precision + recall);

  return { accuracy, precision, recall, f1Score };
}

export function evaluatePredictions(
  predictions: StudentPrediction[],
): EvaluationResult {
  if (predictions.length === 0) {
    throw new Error("Cannot evaluate an empty dataset.");
  }

  const confusionMatrix = calculateConfusionMatrix(predictions);
  const metrics = calculateClassificationMetrics(confusionMatrix);

  return {
    loss: calculateAverageLoss(predictions),
    ...metrics,
    confusionMatrix,
    predictions,
  };
}