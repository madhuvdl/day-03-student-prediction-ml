import { describe, expect, it } from "vitest";
import { splitDataset, splitDatasetStratified } from "../data/split.js";
import { students } from "../data/students.js";
import { generateSyntheticStudents } from "../data/synthetic.js";
import {
  calculateClassificationMetrics,
  calculateConfusionMatrix,
  evaluatePredictions,
  calculateAverageLoss,
} from "../evaluation/metrics.js";
import {
  normalizeFeatures,
  sigmoid,
} from "../ml/logisticRegression.js";
import { predictStudents } from "../ml/predict.js";
import { trainModel } from "../ml/train.js";

describe("student prediction model", () => {
  it("creates disjoint reproducible dataset splits", () => {
    const first = splitDataset(students, 42);
    const second = splitDataset(students, 42);
    const splitRecords = [
      ...first.training,
      ...first.validation,
      ...first.testing,
    ];

    expect(first).toEqual(second);
    expect([first.training.length, first.validation.length, first.testing.length])
      .toEqual([14, 3, 3]);
    expect(new Set(splitRecords).size).toBe(students.length);
  });

  it("creates reproducible stratified splits with both classes", () => {
    const records = generateSyntheticStudents(200, 2026);
    const first = splitDatasetStratified(records, 42);
    const second = splitDatasetStratified(records, 42);
    const splits = [first.training, first.validation, first.testing];
    const allRecords = splits.flat();

    expect(first).toEqual(second);
    expect(splits.map((split) => split.length)).toEqual([140, 30, 30]);
    expect(
      splits.map((split) => ({
        pass: split.filter((record) => record.passed === 1).length,
        fail: split.filter((record) => record.passed === 0).length,
      })),
    ).toEqual([
      { pass: 70, fail: 70 },
      { pass: 15, fail: 15 },
      { pass: 15, fail: 15 },
    ]);
    expect(new Set(allRecords).size).toBe(records.length);
  });

  it("rejects stratified data without enough records in each class", () => {
    expect(() =>
      splitDatasetStratified(
        [
          ...students.filter((student) => student.passed === 0).slice(0, 2),
          ...students.filter((student) => student.passed === 1).slice(0, 3),
        ],
        42,
      ),
    ).toThrow("At least 6 records");
  });

  it("normalizes student features to comparable ranges", () => {
    expect(
      normalizeFeatures({
        studyHours: 5,
        attendance: 80,
        practiceScore: 65,
      }),
    ).toEqual({
      studyHours: 0.5,
      attendance: 0.8,
      practiceScore: 0.65,
    });
  });

  it("maps zero score to a fifty percent sigmoid probability", () => {
    expect(sigmoid(0)).toBeCloseTo(0.5, 10);
    expect(sigmoid(-10)).toBeLessThan(0.5);
    expect(sigmoid(10)).toBeGreaterThan(0.5);
  });

  it("uses binary cross-entropy for evaluation loss", () => {
    const predictions = [
      {
        student: students[0],
        probability: 0.25,
        percentage: 25,
        predicted: 0 as const,
        result: "Fail" as const,
        correct: true,
      },
      {
        student: students[students.length - 5],
        probability: 0.8,
        percentage: 80,
        predicted: 1 as const,
        result: "Pass" as const,
        correct: true,
      },
    ];
    const expected = (-Math.log(0.75) - Math.log(0.8)) / 2;

    expect(calculateAverageLoss(predictions)).toBeCloseTo(expected, 10);
  });

  it("calculates accuracy, precision, recall, and F1 from confusion counts", () => {
    const metrics = calculateClassificationMetrics({
      truePositive: 6,
      trueNegative: 2,
      falsePositive: 1,
      falseNegative: 3,
    });

    expect(metrics.accuracy).toBeCloseTo(8 / 12, 10);
    expect(metrics.precision).toBeCloseTo(6 / 7, 10);
    expect(metrics.recall).toBeCloseTo(6 / 9, 10);
    expect(metrics.f1Score).toBeCloseTo(0.75, 10);
  });

  it("returns zero metrics when their denominators are zero", () => {
    expect(
      calculateClassificationMetrics({
        truePositive: 0,
        trueNegative: 0,
        falsePositive: 0,
        falseNegative: 0,
      }),
    ).toEqual({
      accuracy: 0,
      precision: 0,
      recall: 0,
      f1Score: 0,
    });
  });

  it("builds a complete confusion matrix", () => {
    const prediction = (
      actual: 0 | 1,
      predicted: 0 | 1,
    ) => ({
      student: {
        studyHours: 5,
        attendance: 70,
        practiceScore: 60,
        passed: actual,
      },
      probability: predicted,
      percentage: predicted * 100,
      predicted,
      result: (predicted === 1 ? "Pass" : "Fail") as "Pass" | "Fail",
      correct: actual === predicted,
    });

    expect(
      calculateConfusionMatrix([
        prediction(1, 1),
        prediction(1, 0),
        prediction(0, 0),
        prediction(0, 1),
      ]),
    ).toEqual({
      truePositive: 1,
      trueNegative: 1,
      falsePositive: 1,
      falseNegative: 1,
    });
  });

  it("evaluates validation and testing without changing learned weights", () => {
    const dataset = splitDataset(students, 42);
    const training = trainModel(dataset.training, {
      epochs: 1000,
      learningRate: 0.1,
    });
    const learnedWeights = { ...training.weights };
    const validation = evaluatePredictions(
      predictStudents(dataset.validation, training.weights),
    );
    const testing = evaluatePredictions(
      predictStudents(dataset.testing, training.weights),
    );
    const matrix = validation.confusionMatrix;

    expect(training.weights).toEqual(learnedWeights);
    expect(validation.predictions).toHaveLength(3);
    expect(testing.predictions).toHaveLength(3);
    expect(
      matrix.truePositive +
        matrix.trueNegative +
        matrix.falsePositive +
        matrix.falseNegative,
    ).toBe(3);
  });
});