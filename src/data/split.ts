import type { StudentRecord } from "./students.js";

export interface DatasetSplit {
  training: StudentRecord[];
  validation: StudentRecord[];
  testing: StudentRecord[];
}

// Seeded random number generator.
// The same seed produces the same sequence of numbers.
function createRandom(seed: number): () => number {
  let state = seed;

  return () => {
    state |= 0;
    state = (state + 0x6d2b79f5) | 0;

    let value = Math.imul(state ^ (state >>> 15), 1 | state);
    value ^= value + Math.imul(value ^ (value >>> 7), 61 | value);

    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffle<T>(items: T[], seed: number): T[] {
  const result = [...items];
  const random = createRandom(seed);

  for (let i = result.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));

    [result[i], result[j]] = [result[j], result[i]];
  }

  return result;
}

export function splitDataset(
  records: StudentRecord[],
  seed = 42,
): DatasetSplit {
  if (records.length < 3) {
    throw new Error("At least 3 records are required.");
  }

  const shuffled = shuffle(records, seed);

  const trainingEnd = Math.floor(records.length * 0.7);
  const validationEnd = Math.floor(records.length * 0.85);

  return {
    training: shuffled.slice(0, trainingEnd),
    validation: shuffled.slice(trainingEnd, validationEnd),
    testing: shuffled.slice(validationEnd),
  };
}

export function splitDatasetStratified(
  records: StudentRecord[],
  seed = 42,
): DatasetSplit {
  if (records.length < 6) {
    throw new Error("At least 6 records are required for stratified splitting.");
  }

  const byClass: Record<0 | 1, StudentRecord[]> = {
    0: records.filter((record) => record.passed === 0),
    1: records.filter((record) => record.passed === 1),
  };

  if (byClass[0].length < 3 || byClass[1].length < 3) {
    throw new Error("Each class needs at least 3 records for stratified splitting.");
  }

  const training: StudentRecord[] = [];
  const validation: StudentRecord[] = [];
  const testing: StudentRecord[] = [];

  for (const classLabel of [0, 1] as const) {
    const classRecords = shuffle(byClass[classLabel], seed + classLabel);
    const trainingEnd = Math.floor(classRecords.length * 0.7);
    const validationEnd = Math.floor(classRecords.length * 0.85);

    training.push(...classRecords.slice(0, trainingEnd));
    validation.push(...classRecords.slice(trainingEnd, validationEnd));
    testing.push(...classRecords.slice(validationEnd));
  }

  return {
    training: shuffle(training, seed),
    validation: shuffle(validation, seed + 1),
    testing: shuffle(testing, seed + 2),
  };
}
