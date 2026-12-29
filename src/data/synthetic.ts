import type { StudentRecord } from "./students.js";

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

function randomInteger(
  random: () => number,
  minimum: number,
  maximum: number,
): number {
  return Math.floor(random() * (maximum - minimum + 1)) + minimum;
}

export function generateSyntheticStudents(
  count = 200,
  seed = 2026,
): StudentRecord[] {
  if (count < 2) {
    throw new Error("At least 2 synthetic records are required.");
  }

  const random = createRandom(seed);
  const records: StudentRecord[] = [];

  for (let index = 0; index < count; index++) {
    const expectedClass: 0 | 1 = index % 2 === 0 ? 1 : 0;
    const studyHours =
      expectedClass === 1
        ? randomInteger(random, 4, 10)
        : randomInteger(random, 0, 5);
    const attendance =
      expectedClass === 1
        ? randomInteger(random, 65, 100)
        : randomInteger(random, 30, 75);
    const practiceScore =
      expectedClass === 1
        ? randomInteger(random, 55, 100)
        : randomInteger(random, 10, 65);

    records.push({
      studyHours,
      attendance,
      practiceScore,
      passed: expectedClass,
    });
  }

  return records;
}
