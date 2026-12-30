import type { StudentRecord } from "../data/students.js";
import {
  normalizeFeatures,
  calculateWeightedScore,
  sigmoid,
} from "./logisticRegression.js";

import type { Weights } from "./logisticRegression.js";

export interface TrainingResult {
  weights: Weights;
  finalLoss: number;
  lossHistory: number[];
}

export interface TrainingConfig {
  epochs: number;
  learningRate: number;
}

function calculateLoss(records: StudentRecord[], weights: Weights): number {
  const epsilon = 1e-15;

  const totalLoss = records.reduce((sum, record) => {
    const features = normalizeFeatures({
      studyHours: record.studyHours,
      attendance: record.attendance,
      practiceScore: record.practiceScore,
    });

    const score = calculateWeightedScore(features, weights);
    const probability = Math.min(
      1 - epsilon,
      Math.max(epsilon, sigmoid(score)),
    );

    const y = record.passed;

    const loss = -(
      y * Math.log(probability) +
      (1 - y) * Math.log(1 - probability)
    );

    return sum + loss;
  }, 0);

  return totalLoss / records.length;
}

export function trainModel(
  records: StudentRecord[],
  config: TrainingConfig,
): TrainingResult {
  const { epochs, learningRate } = config;

  if (records.length === 0) {
    throw new Error("Training dataset cannot be empty.");
  }

  if (epochs <= 0 || learningRate <= 0) {
    throw new Error("Epochs and learning rate must be positive.");
  }

  // Start with zero weights.
  const weights: Weights = {
    studyHours: 0,
    attendance: 0,
    practiceScore: 0,
    bias: 0,
  };

  const lossHistory: number[] = [];

  for (let epoch = 0; epoch < epochs; epoch++) {
    let studyGradient = 0;
    let attendanceGradient = 0;
    let practiceGradient = 0;
    let biasGradient = 0;

    for (const record of records) {
      const features = normalizeFeatures({
        studyHours: record.studyHours,
        attendance: record.attendance,
        practiceScore: record.practiceScore,
      });

      const score = calculateWeightedScore(features, weights);
      const probability = sigmoid(score);

      const error = probability - record.passed;

      studyGradient += error * features.studyHours;
      attendanceGradient += error * features.attendance;
      practiceGradient += error * features.practiceScore;
      biasGradient += error;
    }

    const count = records.length;

    // Average the gradients.
    studyGradient /= count;
    attendanceGradient /= count;
    practiceGradient /= count;
    biasGradient /= count;

    // Update model weights.
    weights.studyHours -= learningRate * studyGradient;
    weights.attendance -= learningRate * attendanceGradient;
    weights.practiceScore -= learningRate * practiceGradient;
    weights.bias -= learningRate * biasGradient;

    // Record loss after updating weights.
    lossHistory.push(calculateLoss(records, weights));
  }

  return {
    weights,
    finalLoss: lossHistory[lossHistory.length - 1],
    lossHistory,
  };
}
