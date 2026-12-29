import type { StudentRecord } from "../data/students.js";
import { predict } from "./logisticRegression.js";
import type { Prediction, Weights } from "./logisticRegression.js";

export interface StudentPrediction {
  student: StudentRecord;
  probability: number;
  percentage: number;
  predicted: 0 | 1;
  result: Prediction["result"];
  correct: boolean;
}

export function predictStudent(
  student: StudentRecord,
  weights: Weights,
  threshold = 0.5,
): StudentPrediction {
  const prediction = predict(student, weights, threshold);
  const predicted: 0 | 1 = prediction.result === "Pass" ? 1 : 0;

  return {
    student,
    probability: prediction.probability,
    percentage: prediction.percentage,
    predicted,
    result: prediction.result,
    correct: predicted === student.passed,
  };
}

export function predictStudents(
  students: StudentRecord[],
  weights: Weights,
  threshold = 0.5,
): StudentPrediction[] {
  return students.map((student) =>
    predictStudent(student, weights, threshold),
  );
}