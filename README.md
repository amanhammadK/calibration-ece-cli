# Medical Symptom Checker 100k

[![TypeScript](https://img.shields.io/badge/typescript-5.0+-3178C6.svg?style=for-the-badge&logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-3776AB.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![LangChain](https://img.shields.io/badge/langchain-agent-3C3C3C.svg?style=for-the-badge)](https://www.langchain.com/)
[![License](https://img.shields.io/badge/license-commercial-FF6B6B.svg?style=for-the-badge)](LICENSE)

> Healthcare ML dataset with 100k+ symptom-disease records, diagnostic pathway suggestions, severity pattern analysis, and LangChain agent integration.

---

## Overview

Medical Symptom Checker 100k is a comprehensive healthcare analytics platform built on a curated dataset of 100,000+ symptom-disease records. It provides statistical analysis, symptom-disease correlation, seasonal pattern detection, and diagnostic pathway suggestions -- all accessible through a TypeScript core API and a LangChain-powered Python agent.

### Key Features

- **100k+ Records** -- Curated symptom-disease-severity dataset
- **Symptom-Disease Correlation** -- Lift and phi coefficient analysis
- **Severity Pattern Analysis** -- Distribution, escalation mapping, fever correlation
- **Demographic Risk Factors** -- Age group and gender risk profiling
- **Seasonal Disease Patterns** -- Monthly and seasonal trend decomposition
- **Diagnostic Pathway Suggestions** -- Evidence-based condition ranking
- **LangChain Agent** -- GPT-4 powered research agent with web search
- **MCP Server** -- Tool-based access for AI agent workflows

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                     Client Applications                           │
│                  (API / MCP / LangChain Agent)                    │
└───────────────────────────┬──────────────────────────────────────┘
                            │
┌───────────────────────────▼──────────────────────────────────────┐
│                     MCP Server (stdio)                            │
│                   src/mcpServer.ts                                │
└───────────────────────────┬──────────────────────────────────────┘
                            │
┌───────────────────────────▼──────────────────────────────────────┐
│               Analytics Engine (src/core.ts - 424 lines)          │
│                                                                   │
│  ┌────────────────────────────────────────────────────────────┐  │
│  │  Data Layer                                                 │  │
│  │  ├── JSON Dataset (100k+ records)                           │  │
│  │  ├── Query Engine (filter, sort, paginate)                  │  │
│  │  └── Statistics (numeric + categorical)                     │  │
│  └────────────────────────────────────────────────────────────┘  │
│                                                                   │
│  ┌────────────────────────────────────────────────────────────┐  │
│  │  Analytics Modules                                          │  │
│  │  ├── Symptom-Disease Correlation (lift, phi, conditional)  │  │
│  │  ├── Severity Patterns (distribution, escalation, fever)   │  │
│  │  ├── Demographic Risk (age groups, gender, correlation)    │  │
│  │  ├── Seasonal Patterns (monthly, seasonal decomposition)   │  │
│  │  └── Diagnostic Pathways (condition frequency ranking)     │  │
│  └────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────┘
                            │
┌───────────────────────────▼──────────────────────────────────────┐
│                   LangChain Agent (main.py)                       │
│              GPT-4 + DuckDuckGo Search + Wikipedia               │
└──────────────────────────────────────────────────────────────────┘
```

---

## Dataset Schema

| Field | Type | Description |
|---|---|---|
| `id` | string | Unique record identifier |
| `primary_symptom` | string | Main presenting symptom |
| `symptoms` | string[] | All reported symptoms |
| `possible_conditions` | string[] | Differential diagnosis |
| `severity` | string | Mild / Moderate / Severe / Critical |
| `urgency` | string | Low / Medium / High / Emergency |
| `patient_age` | number | Patient age |
| `patient_gender` | string | Patient gender |
| `body_region` | string | Affected body region |
| `temperature_celsius` | number | Body temperature |
| `duration_days` | number | Symptom duration |
| `follow_up_needed` | boolean | Follow-up required |
| `timestamp` | string | Record timestamp |

---

## Installation

### From Source

```bash
git clone https://github.com/amanhammadK/medical-symptom-checker-100k.git
cd medical-symptom-checker-100k

# TypeScript
npm install

# Python
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Docker

```bash
docker build -t medical-symptom-checker:latest .
docker run -p 8080:8080 medical-symptom-checker:latest
```

### Environment Setup

```bash
cp .env.example .env
# Set OPENAI_API_KEY for LangChain agent
```

---

## Quick Start

### TypeScript API

```typescript
import { query, stats, symptomDiseaseCorrelation } from "./src/core";

// Query records
const results = await query({ severity: "Severe" }, 10, 0);
console.log(`Found ${results.total} severe cases`);

// Get dataset statistics
const statistics = await stats(["patient_age", "temperature_celsius"]);
console.log(statistics.numericFields);

// Symptom-disease correlation analysis
const correlations = await symptomDiseaseCorrelation();
console.log(correlations.strongestAssociations);
```

### LangChain Agent

```python
from main import run_real_agent

result = run_real_agent(
    "What are the most common symptoms associated with myocardial infarction?"
)
print(result)
```

### CLI

```bash
python main.py
```

---

## API Reference

### `query(filters, limit, offset, sortBy?, sortDir?)`

Query records with filtering, sorting, and pagination.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `filters` | `DataRecord` | `{}` | Key-value filters |
| `limit` | `number` | `25` | Max records to return |
| `offset` | `number` | `0` | Pagination offset |
| `sortBy` | `string?` | -- | Sort field |
| `sortDir` | `"asc" \| "desc"` | `"asc"` | Sort direction |

**Returns:** `{ total, returned, offset, records }`

### `stats(fields?)`

Compute descriptive statistics for numeric and categorical fields.

### `symptomDiseaseCorrelation()`

Compute symptom-condition associations using lift and phi coefficients.

**Returns:**

```typescript
{
  total: number;
  pairs: number;
  strongestAssociations: Array<{
    symptom: string;
    condition: string;
    coOccurrences: number;
    lift: number;
    phiCoefficient: number;
    conditionalProbabilityPct: number;
  }>;
  mostDistinctiveSymptomSignals: Array<{
    symptom: string;
    topCondition: object;
  }>;
}
```

### `severityPatterns()`

Severity distribution with fever correlation and escalation mapping.

### `demographicRiskFactors()`

Age group and gender risk profiling with severity correlation.

### `seasonalDiseasePatterns()`

Monthly and seasonal trend analysis with peak/trough detection.

### `diagnosticPathwaySuggestion()`

Evidence-based diagnostic pathway ranking from condition frequencies.

---

## Analytics Modules

### Symptom-Disease Correlation

Measures statistical association between symptoms and conditions:

- **Lift**: How much more likely a condition appears with a symptom vs. baseline
- **Phi Coefficient**: Binary correlation strength (-1 to +1)
- **Conditional Probability**: P(condition | symptom)

### Severity Patterns

- Distribution across Mild/Moderate/Severe/Critical
- Average age, temperature, and duration per severity
- Escalation mapping by body region
- Fever vs. severity correlation

### Demographic Risk Factors

- Age group risk profiling (pediatric, young adult, adult, middle-aged, senior)
- Gender-based risk comparison
- Pearson correlation: age vs. severity

### Seasonal Patterns

- Monthly case volume trends
- Seasonal decomposition (Winter/Spring/Summer/Fall)
- Peak and trough month identification
- Seasonality index calculation

---

## Testing

```bash
# TypeScript
npm test

# Python
pytest tests/ -v
```

---

## Project Structure

```
medical-symptom-checker-100k/
├── src/
│   ├── core.ts              # Analytics engine (424 lines)
│   ├── index.ts             # Entry point
│   ├── mcpServer.ts         # MCP server
│   └── validation.ts        # Input validation
├── main.py                  # LangChain agent entry point
├── data/
│   └── dataset.json         # 100k+ symptom records
├── scripts/                 # Data generation scripts
├── tests/                   # Test suite
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## License

Commercial License. See [LICENSE](LICENSE) for details.

---

<p align="center"><i>Medical Symptom Checker 100k -- Enterprise Healthcare Analytics v1.0.0</i></p>
