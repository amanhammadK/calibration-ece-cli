import * as fs from 'fs';
import * as path from 'path';

interface MedicalRecord {
  id: string;
  timestamp: string;
  primary_symptom: string;
  symptoms: string[];
  possible_conditions: string[];
  severity: string;
  urgency: string;
  patient_age: number;
  patient_gender: string;
  body_region: string;
  duration_days: number;
  temperature_celsius: number | null;
  recommendations: string[];
  follow_up_needed: boolean;
}

let dataset: MedicalRecord[] = [];

function loadDataset(): MedicalRecord[] {
  if (dataset.length === 0) {
    const dataPath = path.join(__dirname, '..', 'data', 'dataset.json');
    dataset = JSON.parse(fs.readFileSync(dataPath, 'utf-8'));
  }
  return dataset;
}

export async function processItem(input: string, params: any = {}): Promise<any> {
  const data = loadDataset();
  const query = (input || '').toLowerCase();

  if (params.action === 'stats') {
    const total = data.length;
    const severityDist: Record<string, number> = { Mild: 0, Moderate: 0, Severe: 0, Critical: 0 };
    const urgencyDist: Record<string, number> = { Low: 0, Medium: 0, High: 0, Emergency: 0 };
    const symptomCounts: Record<string, number> = {};
    const ageGroups: Record<string, number> = { '0-17': 0, '18-35': 0, '36-55': 0, '56-75': 0, '76+': 0 };
    let totalTemp = 0;
    let tempCount = 0;
    let followUpCount = 0;
    for (const r of data) {
      severityDist[r.severity]++;
      urgencyDist[r.urgency]++;
      symptomCounts[r.primary_symptom] = (symptomCounts[r.primary_symptom] || 0) + 1;
      if (r.patient_age <= 17) ageGroups['0-17']++;
      else if (r.patient_age <= 35) ageGroups['18-35']++;
      else if (r.patient_age <= 55) ageGroups['36-55']++;
      else if (r.patient_age <= 75) ageGroups['56-75']++;
      else ageGroups['76+']++;
      if (r.temperature_celsius !== null) { totalTemp += r.temperature_celsius; tempCount++; }
      if (r.follow_up_needed) followUpCount++;
    }
    const topSymptoms = Object.entries(symptomCounts).sort((a, b) => b[1] - a[1]).slice(0, 10);
    return {
      status: 'completed',
      input,
      result: {
        totalRecords: total,
        averageTemperature: tempCount > 0 ? +(totalTemp / tempCount).toFixed(1) : null,
        followUpRequiredPercent: +((followUpCount / total) * 100).toFixed(1),
        severityDistribution: severityDist,
        urgencyDistribution: urgencyDist,
        ageGroupDistribution: ageGroups,
        topSymptoms,
      },
      timestamp: new Date().toISOString(),
    };
  }

  if (params.action === 'search') {
    const keyword = query;
    const matches = data.filter(
      (r) =>
        r.primary_symptom.toLowerCase().includes(keyword) ||
        r.symptoms.some((s) => s.toLowerCase().includes(keyword)) ||
        r.possible_conditions.some((c) => c.toLowerCase().includes(keyword))
    );
    return { status: 'completed', input, result: { count: matches.length, records: matches.slice(0, params.limit || 50) }, timestamp: new Date().toISOString() };
  }

  if (params.action === 'bySymptom') {
    const symptom = input;
    const matches = data.filter((r) => r.primary_symptom.toLowerCase().includes(symptom.toLowerCase()));
    const severityBreakdown: Record<string, number> = {};
    for (const r of matches) severityBreakdown[r.severity] = (severityBreakdown[r.severity] || 0) + 1;
    const avgAge = matches.length > 0 ? +(matches.reduce((s, r) => s + r.patient_age, 0) / matches.length).toFixed(1) : 0;
    return { status: 'completed', input, result: { symptom, totalCases: matches.length, averageAge: avgAge, severityBreakdown, records: matches.slice(0, params.limit || 20) }, timestamp: new Date().toISOString() };
  }

  if (params.action === 'assess') {
    const symptomInput = input;
    const matchingSymptoms = symptomInput.split(',').map((s) => s.trim().toLowerCase());
    const matches = data.filter((r) =>
      matchingSymptoms.some((s) => r.symptoms.map((rs) => rs.toLowerCase()).includes(s) || r.primary_symptom.toLowerCase().includes(s))
    );
    const conditionCounts: Record<string, number> = {};
    for (const r of matches) {
      for (const c of r.possible_conditions) conditionCounts[c] = (conditionCounts[c] || 0) + 1;
    }
    const sortedConditions = Object.entries(conditionCounts).sort((a, b) => b[1] - a[1]).slice(0, 5);
    const urgentCount = matches.filter((r) => r.urgency === 'High' || r.urgency === 'Emergency').length;
    return {
      status: 'completed',
      input,
      result: {
        queriedSymptoms: matchingSymptoms,
        matchingCases: matches.length,
        suggestedConditions: sortedConditions.map(([condition, count]) => ({ condition, count, confidence: +(count / matches.length).toFixed(3) })),
        urgentCasesPercent: matches.length > 0 ? +((urgentCount / matches.length) * 100).toFixed(1) : 0,
      },
      timestamp: new Date().toISOString(),
    };
  }

  const filtered = data.filter(
    (r) => r.id.toLowerCase().includes(query) || r.primary_symptom.toLowerCase().includes(query)
  );
  return { status: 'completed', input, result: { count: filtered.length, records: filtered.slice(0, params.limit || 20) }, timestamp: new Date().toISOString() };
}