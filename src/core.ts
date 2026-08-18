import { readFileSync } from "fs";
import { fileURLToPath } from "url";
import { dirname, join } from "path";

const __dirname = dirname(fileURLToPath(import.meta.url));
const DATA_PATH = join(__dirname, "..", "data", "dataset.json");

export interface DataRecord { [key: string]: any; }

function load(): DataRecord[] {
  try {
    return JSON.parse(readFileSync(DATA_PATH, "utf-8"));
  } catch {
    return [];
  }
}

function numericValues(rows: DataRecord[], field: string): number[] {
  return rows.map((r) => r[field]).filter((v) => typeof v === "number" && !isNaN(v));
}

function mean(vals: number[]): number { return vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : 0; }
function stddev(vals: number[]): number {
  if (vals.length < 2) return 0;
  const m = mean(vals);
  return Math.sqrt(vals.reduce((s, v) => s + (v - m) ** 2, 0) / (vals.length - 1));
}
function percentile(vals: number[], p: number): number {
  if (!vals.length) return 0;
  const s = [...vals].sort((a, b) => a - b);
  const idx = (p / 100) * (s.length - 1);
  const lo = Math.floor(idx), hi = Math.ceil(idx);
  return lo === hi ? s[lo] : s[lo] + (s[hi] - s[lo]) * (idx - lo);
}
function median(vals: number[]): number { return percentile(vals, 50); }
function round(n: number | null | undefined, dp = 2): number | null {
  if (n == null || isNaN(n)) return null;
  return Math.round(n * 10 ** dp) / 10 ** dp;
}
function monthOf(ts: string): number {
  const d = new Date(ts);
  return isNaN(d.getTime()) ? 0 : d.getMonth() + 1;
}
function seasonOf(ts: string): string {
  const m = monthOf(ts);
  return m === 0 ? "unknown" : ["Winter", "Spring", "Summer", "Fall"][Math.floor(((m + 9) % 12) / 3)];
}
function ageGroupOf(age: number): string {
  if (age < 18) return "pediatric_0_17";
  if (age < 30) return "young_adult_18_29";
  if (age < 50) return "adult_30_49";
  if (age < 65) return "middle_aged_50_64";
  return "senior_65_plus";
}
function severityScoreOf(severity: string): number {
  return { Mild: 1, Moderate: 2, Severe: 3, Critical: 4 }[severity] ?? 0;
}
function urgencyScoreOf(urgency: string): number {
  return { Low: 1, Medium: 2, High: 3, Emergency: 4 }[urgency] ?? 0;
}
function listify(v: any): string[] {
  if (Array.isArray(v)) return v.map((x) => String(x));
  if (v == null || v === "") return [];
  return String(v).split(",").map((s) => s.trim()).filter(Boolean);
}

export interface QueryResult {
  total: number;
  returned: number;
  offset: number;
  records: DataRecord[];
}

export async function query(
  filters: DataRecord = {},
  limit = 25,
  offset = 0,
  sortBy?: string,
  sortDir: "asc" | "desc" = "asc"
): Promise<QueryResult> {
  let rows = load();
  for (const [key, value] of Object.entries(filters)) {
    rows = rows.filter((r) => String(r[key]) === String(value));
  }
  if (sortBy) {
    rows.sort((a, b) => {
      const va = a[sortBy], vb = b[sortBy];
      if (va === vb) return 0;
      const cmp = va < vb ? -1 : 1;
      return sortDir === "asc" ? cmp : -cmp;
    });
  }
  const total = rows.length;
  const records = rows.slice(offset, offset + limit);
  return { total, returned: records.length, offset, records };
}

export async function getRecord(idValue: string, idField = "id"): Promise<DataRecord | null> {
  const rows = load();
  return rows.find((r) => String(r[idField]) === String(idValue)) ?? null;
}

export async function stats(fields?: string[]): Promise<DataRecord> {
  const rows = load();
  const numeric: Record<string, number[]> = {};
  const categorical: Record<string, Record<string, number>> = {};
  for (const r of rows) {
    for (const [k, v] of Object.entries(r)) {
      if (fields && !fields.includes(k)) continue;
      if (typeof v === "number" && !isNaN(v)) {
        (numeric[k] = numeric[k] || []).push(v);
      } else if (typeof v === "string" || typeof v === "boolean") {
        const key = String(v);
        if (!categorical[k]) categorical[k] = {};
        categorical[k][key] = (categorical[k][key] || 0) + 1;
      }
    }
  }
  const numericFields: Record<string, any> = {};
  for (const [k, vals] of Object.entries(numeric)) {
    numericFields[k] = {
      min: round(Math.min(...vals)), max: round(Math.max(...vals)),
      mean: round(mean(vals)), median: round(median(vals)),
      stddev: round(stddev(vals)), p25: round(percentile(vals, 25)),
      p75: round(percentile(vals, 75)), p95: round(percentile(vals, 95)),
    };
  }
  return { count: rows.length, numericFields, categoricalFields: categorical };
}

/* ------------------------- Symptom Analytics ------------------------- */

export async function symptomDiseaseCorrelation(): Promise<DataRecord> {
  const rows = load();
  const symptomCount: Record<string, number> = {};
  const conditionCount: Record<string, number> = {};
  const joint: Record<string, Record<string, number>> = {};
  const total = rows.length;
  for (const r of rows) {
    const symptoms = listify(r.symptoms);
    const conditions = listify(r.possible_conditions);
    const prim = String(r.primary_symptom);
    for (const s of [...symptoms, prim]) {
      symptomCount[s] = (symptomCount[s] || 0) + 1;
      if (s !== prim) symptomCount[prim] = (symptomCount[prim] || 0) + 1;
    }
    for (const c of conditions) conditionCount[c] = (conditionCount[c] || 0) + 1;
    for (const s of [...symptoms, prim]) {
      (joint[s] = joint[s] || {});
      for (const c of conditions) joint[s][c] = (joint[s][c] || 0) + 1;
    }
  }
  const correlations: DataRecord[] = [];
  for (const [s, cMap] of Object.entries(joint)) {
    for (const [c, both] of Object.entries(cMap)) {
      const sTotal = symptomCount[s] || 0;
      const cTotal = conditionCount[c] || 0;
      const pS = sTotal / total, pC = cTotal / total, pBoth = both / total;
      const lift = pS * pC ? pBoth / (pS * pC) : 0;
      const phi = (pBoth - pS * pC) / (Math.sqrt(pS * (1 - pS) * pC * (1 - pC)) || 1);
      correlations.push({
        symptom: s,
        condition: c,
        coOccurrences: both,
        symptomFrequency: sTotal,
        conditionFrequency: cTotal,
        lift: round(lift, 3),
        phiCoefficient: round(phi, 3),
        conditionalProbabilityPct: round((both / sTotal) * 100),
      });
    }
  }
  correlations.sort((a, b) => b.lift - a.lift);
  const bySymptom: Record<string, DataRecord[]> = {};
  for (const c of correlations) {
    if (!bySymptom[String(c.symptom)]) bySymptom[String(c.symptom)] = [];
    bySymptom[String(c.symptom)].push(c);
  }
  const topSignals = Object.entries(bySymptom)
    .map(([s, list]) => ({
      symptom: s,
      topCondition: list.sort((a, b) => b.lift - a.lift)[0],
      strongestSignal: [...list].sort((a, b) => b.conditionalProbabilityPct - a.conditionalProbabilityPct)[0],
    }))
    .filter((x) => x.topCondition.lift >= 1.5)
    .sort((a, b) => b.topCondition.lift - a.topCondition.lift)
    .slice(0, 12);
  return {
    total,
    pairs: correlations.length,
    strongestAssociations: correlations.slice(0, 10),
    mostDistinctiveSymptomSignals: topSignals,
  };
}

export async function severityPatterns(): Promise<DataRecord> {
  const rows = load();
  const bySeverity: Record<string, DataRecord[]> = {};
  for (const r of rows) (bySeverity[String(r.severity)] = bySeverity[String(r.severity)] || []).push(r);
  const distribution = Object.entries(bySeverity).map(([sev, group]) => ({
    severity: sev,
    count: group.length,
    sharePct: round((group.length / rows.length) * 100),
    avgAge: round(mean(numericValues(group, "patient_age"))),
    avgDurationDays: round(mean(numericValues(group, "duration_days"))),
    avgTemperature: round(mean(numericValues(group, "temperature_celsius"))),
    followUpRatePct: round((group.filter((r) => r.follow_up_needed === true || r.follow_up_needed === "true").length / group.length) * 100),
    urgencyMix: (() => {
      const m: Record<string, number> = {};
      for (const g of group) m[String(g.urgency)] = (m[String(g.urgency)] || 0) + 1;
      return Object.entries(m).sort((a, b) => b[1] - a[1]);
    })(),
  })).sort((a, b) => severityScoreOf(a.severity) - severityScoreOf(b.severity));
  const escalation: DataRecord[] = [];
  for (let s = 1; s <= 4; s++) {
    const group = rows.filter((r) => severityScoreOf(String(r.severity)) === s);
    const bodyRegions: Record<string, number> = {};
    for (const g of group) bodyRegions[String(g.body_region)] = (bodyRegions[String(g.body_region)] || 0) + 1;
    escalation.push({
      severity: ["Mild", "Moderate", "Severe", "Critical"][s - 1],
      count: group.length,
      topBodyRegions: Object.entries(bodyRegions).sort((a, b) => b[1] - a[1]).slice(0, 3),
    });
  }
  const tempRows = rows.filter((r) => isFinite(Number(r.temperature_celsius)));
  const tempBySeverity: Record<string, number[]> = {};
  for (const r of tempRows) {
    const k = severityScoreOf(String(r.severity));
    const label = ["", "Mild", "Moderate", "Severe", "Critical"][k] || "Unknown";
    (tempBySeverity[label] = tempBySeverity[label] || []).push(Number(r.temperature_celsius));
  }
  return {
    distribution,
    feverVsSeverity: Object.entries(tempBySeverity).map(([sev, vals]) => ({
      severity: sev, n: vals.length, meanTemp: round(mean(vals)), feverSharePct: round((vals.filter((v) => v > 38).length / vals.length) * 100),
    })),
    escalationMap: escalation,
    overall: {
      avgDurationDays: round(mean(numericValues(rows, "duration_days"))),
      followUpRatePct: round((rows.filter((r) => r.follow_up_needed === true || r.follow_up_needed === "true").length / rows.length) * 100),
    },
  };
}

export async function demographicRiskFactors(): Promise<DataRecord> {
  const rows = load();
  const byAgeGroup: Record<string, DataRecord[]> = {};
  const byGender: Record<string, DataRecord[]> = {};
  for (const r of rows) {
    const ag = ageGroupOf(Number(r.patient_age));
    (byAgeGroup[ag] = byAgeGroup[ag] || []).push(r);
    (byGender[String(r.patient_gender)] = byGender[String(r.patient_gender)] || []).push(r);
  }
  const ageGroups = Object.entries(byAgeGroup).map(([g, group]) => {
    const critical = group.filter((r) => String(r.severity) === "Critical").length;
    const emergency = group.filter((r) => String(r.urgency) === "Emergency").length;
    return {
      ageGroup: g,
      count: group.length,
      sharePct: round((group.length / rows.length) * 100),
      criticalSharePct: round((critical / group.length) * 100),
      emergencySharePct: round((emergency / group.length) * 100),
      followUpSharePct: round((group.filter((r) => r.follow_up_needed === true || r.follow_up_needed === "true").length / group.length) * 100),
      topPrimarySymptoms: (() => {
        const m: Record<string, number> = {};
        for (const x of group) m[String(x.primary_symptom)] = (m[String(x.primary_symptom)] || 0) + 1;
        return Object.entries(m).sort((a, b) => b[1] - a[1]).slice(0, 3).map(([k]) => k);
      })(),
    };
  }).sort((a, b) => (b.criticalSharePct ?? 0) - (a.criticalSharePct ?? 0));
  const genders = Object.entries(byGender).map(([g, group]) => {
    const critical = group.filter((r) => String(r.severity) === "Critical").length;
    const emergency = group.filter((r) => String(r.urgency) === "Emergency").length;
    return {
      gender: g,
      count: group.length,
      criticalSharePct: round((critical / group.length) * 100),
      emergencySharePct: round((emergency / group.length) * 100),
      avgAge: round(mean(numericValues(group, "patient_age"))),
      topBodyRegions: (() => {
        const m: Record<string, number> = {};
        for (const x of group) m[String(x.body_region)] = (m[String(x.body_region)] || 0) + 1;
        return Object.entries(m).sort((a, b) => b[1] - a[1]).slice(0, 3).map(([k]) => k);
      })(),
    };
  });
  const ageSeverityCorr = (() => {
    const ages = numericValues(rows, "patient_age");
    const sev = rows.map((r) => severityScoreOf(String(r.severity)));
    const mAge = mean(ages), mSev = mean(sev);
    let num = 0, dAge = 0, dSev = 0;
    for (let i = 0; i < ages.length; i++) {
      num += (ages[i] - mAge) * (sev[i] - mSev);
      dAge += (ages[i] - mAge) ** 2;
      dSev += (sev[i] - mSev) ** 2;
    }
    return dAge * dSev ? num / Math.sqrt(dAge * dSev) : 0;
  })();
  return {
    ageGroups,
    genders,
    correlationAgeVsSeverity: round(ageSeverityCorr, 3),
    highestRiskAgeGroup: ageGroups[0] || null,
  };
}

export async function seasonalDiseasePatterns(): Promise<DataRecord> {
  const rows = load();
  const byMonth: Record<string, DataRecord[]> = {};
  const bySeason: Record<string, DataRecord[]> = {};
  for (const r of rows) {
    const m = monthOf(String(r.timestamp));
    if (m > 0) (byMonth[`${m}`] = byMonth[`${m}`] || []).push(r);
    (bySeason[seasonOf(String(r.timestamp))] = bySeason[seasonOf(String(r.timestamp))] || []).push(r);
  }
  const monthly = Object.entries(byMonth).sort((a, b) => Number(a[0]) - Number(b[0])).map(([m, group]) => ({
    month: Number(m),
    cases: group.length,
    avgTemperature: round(mean(numericValues(group, "temperature_celsius"))),
    topConditions: (() => {
      const c: Record<string, number> = {};
      for (const r of group) for (const cond of listify(r.possible_conditions)) c[cond] = (c[cond] || 0) + 1;
      return Object.entries(c).sort((a, b) => b[1] - a[1]).slice(0, 3).map(([k]) => k);
    })(),
    topSymptoms: (() => {
      const s: Record<string, number> = {};
      for (const r of group) for (const sym of listify(r.symptoms)) s[sym] = (s[sym] || 0) + 1;
      return Object.entries(s).sort((a, b) => b[1] - a[1]).slice(0, 3).map(([k]) => k);
    })(),
  }));
  const monthlyCounts = monthly.map((m) => m.cases);
  const seasonal = Object.entries(bySeason).map(([s, group]) => ({
    season: s,
    cases: group.length,
    sharePct: round((group.length / rows.length) * 100),
    avgSeverityScore: round(mean(group.map((r) => severityScoreOf(String(r.severity))))),
    dominantConditions: (() => {
      const c: Record<string, number> = {};
      for (const r of group) for (const cond of listify(r.possible_conditions)) c[cond] = (c[cond] || 0) + 1;
      return Object.entries(c).sort((a, b) => b[1] - a[1]).slice(0, 2).map(([k]) => k);
    })(),
  }));
  const peak = monthly.length ? [...monthly].sort((a, b) => b.cases - a.cases)[0] : null;
  const trough = monthly.length ? [...monthly].sort((a, b) => a.cases - b.cases)[0] : null;
  return {
    method: "seasonal_decomposition_of_case_volumes",
    monthly,
    seasonalityIndex: mean(monthlyCounts) ? stddev(monthlyCounts) / mean(monthlyCounts) : 0,
    peakMonth: peak ? { month: peak.month, cases: peak.cases } : null,
    troughMonth: trough ? { month: trough.month, cases: trough.cases } : null,
    seasonal,
  };
}

export async function diagnosticPathwaySuggestion(): Promise<DataRecord> {
  const rows = load();
  const bySymptom: Record<string, { conditions: Record<string, number>; severities: Record<string, number>; regions: Record<string, number>; durations: number[]; followUp: number; count: number }> = {};
  for (const r of rows) {
    const symptoms = [...new Set([...listify(r.symptoms), String(r.primary_symptom)])];
    for (const s of symptoms) {
      const cur = bySymptom[s] || { conditions: {}, severities: {}, regions: {}, durations: [], followUp: 0, count: 0 };
      cur.count += 1;
      cur.durations.push(Number(r.duration_days) || 0);
      if (r.follow_up_needed === true || r.follow_up_needed === "true") cur.followUp += 1;
      for (const c of listify(r.possible_conditions)) cur.conditions[c] = (cur.conditions[c] || 0) + 1;
      cur.severities[String(r.severity)] = (cur.severities[String(r.severity)] || 0) + 1;
      cur.regions[String(r.body_region)] = (cur.regions[String(r.body_region)] || 0) + 1;
      bySymptom[s] = cur;
    }
  }
  const pathways = Object.entries(bySymptom)
    .filter(([, s]) => s.count >= 30)
    .map(([symptom, s]) => {
      const rankedConditions = Object.entries(s.conditions).sort((a, b) => b[1] - a[1]).map(([c, n]) => ({ condition: c, probabilityPct: round((n / s.count) * 100) }));
      const topSeverity = Object.entries(s.severities).sort((a, b) => b[1] - a[1])[0];
      const typicalRegion = Object.entries(s.regions).sort((a, b) => b[1] - a[1])[0];
      return {
        symptom,
        records: s.count,
        topConditions: rankedConditions.slice(0, 3),
        mostLikelyCondition: rankedConditions[0] || null,
        typicalSeverity: topSeverity ? topSeverity[0] : null,
        typicalBodyRegion: typicalRegion ? typicalRegion[0] : null,
        avgDurationDays: round(mean(s.durations)),
        followUpRatePct: round((s.followUp / s.count) * 100),
        urgencyRecommendation: topSeverity && (topSeverity[0] === "Severe" || topSeverity[0] === "Critical") ? "prompt_care" : "routine_evaluation",
      };
    })
    .sort((a, b) => b.records - a.records);
  return {
    method: "evidence-based_pathway_ranking_from_condition_frequencies",
    symptomPathways: pathways.slice(0, 25),
    pathwayCount: pathways.length,
  };
}

/* ------------------------- processItem dispatcher ------------------------- */

export async function processItem(input: string, params: any = {}): Promise<any> {
  const action = (params.action || "query") as string;
  const timestamp = new Date().toISOString();
  try {
    switch (action) {
      case "query":
        return { status: "completed", input, result: await query(params.filters || {}, params.limit || 25, params.offset || 0), timestamp };
      case "stats":
        return { status: "completed", input, result: await stats(params.fields), timestamp };
      case "symptom_disease_correlation":
        return { status: "completed", input, result: await symptomDiseaseCorrelation(), timestamp };
      case "severity_patterns":
        return { status: "completed", input, result: await severityPatterns(), timestamp };
      case "demographic_risk":
        return { status: "completed", input, result: await demographicRiskFactors(), timestamp };
      case "seasonal_patterns":
        return { status: "completed", input, result: await seasonalDiseasePatterns(), timestamp };
      case "diagnostic_pathway":
        return { status: "completed", input, result: await diagnosticPathwaySuggestion(), timestamp };
      default:
        return { status: "error", input, error: `Unknown action: ${action}`, timestamp };
    }
  } catch (e) {
    return { status: "error", input, error: String(e), timestamp };
  }
}