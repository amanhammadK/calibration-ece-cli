import { z } from "zod";
import { readFileSync } from "fs";
import { fileURLToPath } from "url";
import { dirname, join } from "path";

const __dirname = dirname(fileURLToPath(import.meta.url));
const DATA_PATH = join(__dirname, "..", "data", "dataset.json");

export const SymptomRecordSchema = z.object({
  id: z.string(),
  timestamp: z.string(),
  primary_symptom: z.string(),
  symptoms: z.array(z.string()).min(1),
  possible_conditions: z.array(z.string()).min(1),
  severity: z.enum(["Mild", "Moderate", "Severe", "Critical"]),
  urgency: z.enum(["Low", "Medium", "High", "Emergency"]),
  patient_age: z.number().int().min(0).max(120),
  patient_gender: z.enum(["Male", "Female"]),
  body_region: z.string(),
  duration_days: z.number().int().min(0),
  temperature_celsius: z.number().min(35).max(42).nullable().optional(),
  recommendations: z.array(z.string()).min(1),
  follow_up_needed: z.boolean(),
});

export const DatasetSchema = z.array(SymptomRecordSchema);
export type SymptomRecord = z.infer<typeof SymptomRecordSchema>;

export function loadAndValidate(): { valid: SymptomRecord[]; errors: z.ZodError[] } {
  const raw = JSON.parse(readFileSync(DATA_PATH, "utf-8"));
  const valid: SymptomRecord[] = [];
  const errors: z.ZodError[] = [];
  for (const item of raw) {
    const result = SymptomRecordSchema.safeParse(item);
    if (result.success) {
      valid.push(result.data);
    } else {
      errors.push(result.error);
    }
  }
  return { valid, errors };
}

export function validateRecord(record: unknown): record is SymptomRecord {
  return SymptomRecordSchema.safeParse(record).success;
}
