export interface Features {
  studyHours: number;
  attendance: number;
  practiceScore: number;
}

export interface Weights {
  studyHours: number;
  attendance: number;
  practiceScore: number;
  bias: number;
}

export interface Prediction {
  probability: number;
  percentage: number;
  result: "Pass" | "Fail";
}

// Step 1: Normalize input features
export function normalizeFeatures(features: Features): Features {
  return {
    studyHours: features.studyHours / 10,
    attendance: features.attendance / 100,
    practiceScore: features.practiceScore / 100,
  };
}

// Step 2: Calculate weighted score
export function calculateWeightedScore(
  features: Features,
  weights: Weights,
): number {
  return (
    features.studyHours * weights.studyHours +
    features.attendance * weights.attendance +
    features.practiceScore * weights.practiceScore +
    weights.bias
  );
}

// Step 3: Convert weighted score into probability
export function sigmoid(z: number): number {
  return 1 / (1 + Math.exp(-z));
}

// Step 4: Generate prediction
export function predict(
  features: Features,
  weights: Weights,
  threshold = 0.5,
): Prediction {
  const normalized = normalizeFeatures(features);

  const score = calculateWeightedScore(normalized, weights);

  const probability = sigmoid(score);

  return {
    probability,
    percentage: probability * 100,
    result: probability >= threshold ? "Pass" : "Fail",
  };
}
