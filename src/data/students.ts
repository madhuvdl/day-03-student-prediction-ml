export interface StudentRecord {
  studyHours: number;
  attendance: number;
  practiceScore: number;
  passed: 0 | 1;
}

export const students: StudentRecord[] = [
  { studyHours: 1, attendance: 35, practiceScore: 20, passed: 0 },
  { studyHours: 2, attendance: 45, practiceScore: 30, passed: 0 },
  { studyHours: 2, attendance: 55, practiceScore: 40, passed: 0 },
  { studyHours: 3, attendance: 50, practiceScore: 35, passed: 0 },
  { studyHours: 3, attendance: 60, practiceScore: 45, passed: 0 },

  { studyHours: 4, attendance: 65, practiceScore: 50, passed: 0 },
  { studyHours: 4, attendance: 70, practiceScore: 55, passed: 1 },
  { studyHours: 5, attendance: 70, practiceScore: 60, passed: 1 },
  { studyHours: 5, attendance: 75, practiceScore: 65, passed: 1 },
  { studyHours: 6, attendance: 80, practiceScore: 70, passed: 1 },

  { studyHours: 6, attendance: 85, practiceScore: 75, passed: 1 },
  { studyHours: 7, attendance: 90, practiceScore: 80, passed: 1 },
  { studyHours: 8, attendance: 95, practiceScore: 90, passed: 1 },
  { studyHours: 2, attendance: 40, practiceScore: 25, passed: 0 },
  { studyHours: 3, attendance: 55, practiceScore: 42, passed: 0 },

  { studyHours: 4, attendance: 68, practiceScore: 58, passed: 1 },
  { studyHours: 5, attendance: 82, practiceScore: 72, passed: 1 },
  { studyHours: 6, attendance: 60, practiceScore: 48, passed: 0 },
  { studyHours: 7, attendance: 75, practiceScore: 62, passed: 1 },
  { studyHours: 1, attendance: 30, practiceScore: 15, passed: 0 },
];
