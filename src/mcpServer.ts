import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import {
  ListToolsRequestSchema, CallToolRequestSchema,
  type ListToolsResult, type CallToolResult,
} from "@modelcontextprotocol/sdk/types.js";
import {
  query, getRecord, stats,
  symptomDiseaseCorrelation, severityPatterns, demographicRiskFactors,
  seasonalDiseasePatterns, diagnosticPathwaySuggestion, processItem,
} from "./core.js";

export const server = new Server(
  { name: "medical-symptom-checker-100k", version: "2.0.0" },
  { capabilities: { tools: {} } }
);

const text = (r: any): CallToolResult => ({ content: [{ type: "text", text: JSON.stringify(r, null, 2) }] });
const call = async (fn: () => Promise<any>): Promise<CallToolResult> => text(await fn());

server.setRequestHandler(ListToolsRequestSchema, async (): Promise<ListToolsResult> => ({
  tools: [
    {
      name: "query_dataset",
      description: "Filter symptom records by field equality and paginate",
      inputSchema: {
        type: "object",
        properties: {
          filters: { type: "object", description: "e.g. { severity: \"Severe\" }" },
          limit: { type: "number", default: 25 },
          offset: { type: "number", default: 0 },
        },
      },
    },
    {
      name: "get_record",
      description: "Fetch a single record by id field",
      inputSchema: {
        type: "object",
        properties: { idValue: { type: "string" }, idField: { type: "string", default: "id" } },
        required: ["idValue"],
      },
    },
    {
      name: "get_stats",
      description: "Summary statistics for numeric and categorical fields",
      inputSchema: { type: "object", properties: { fields: { type: "array", items: { type: "string" } } } },
    },
    {
      name: "symptom_disease_correlation",
      description: "Lift and phi coefficients linking symptoms to conditions",
      inputSchema: { type: "object", properties: {} },
    },
    {
      name: "severity_patterns",
      description: "Severity distribution, fever correlation, and escalation map by body region",
      inputSchema: { type: "object", properties: {} },
    },
    {
      name: "demographic_risk",
      description: "Critical/emergency rates by age group and gender",
      inputSchema: { type: "object", properties: {} },
    },
    {
      name: "seasonal_patterns",
      description: "Monthly and seasonal case volumes, dominant conditions, and seasonality index",
      inputSchema: { type: "object", properties: {} },
    },
    {
      name: "diagnostic_pathway",
      description: "Evidence-based likely conditions, severity, and urgency per symptom",
      inputSchema: { type: "object", properties: {} },
    },
    {
      name: "process_item",
      description: "Generic dispatcher: params.action = symptom_disease_correlation|severity_patterns|demographic_risk|seasonal_patterns|diagnostic_pathway|query|stats",
      inputSchema: {
        type: "object",
        properties: { input: { type: "string" }, params: { type: "object" } },
      },
    },
  ],
}));

server.setRequestHandler(CallToolRequestSchema, async (request): Promise<CallToolResult> => {
  const { name, arguments: args } = request.params;
  switch (name) {
    case "query_dataset":
      return call(() => query((args?.filters as any) || {}, (args?.limit as number) || 25, (args?.offset as number) || 0));
    case "get_record":
      return call(() => getRecord(args?.idValue as string, (args?.idField as string) || "id"));
    case "get_stats":
      return call(() => stats(args?.fields as string[]));
    case "symptom_disease_correlation":
      return call(() => symptomDiseaseCorrelation());
    case "severity_patterns":
      return call(() => severityPatterns());
    case "demographic_risk":
      return call(() => demographicRiskFactors());
    case "seasonal_patterns":
      return call(() => seasonalDiseasePatterns());
    case "diagnostic_pathway":
      return call(() => diagnosticPathwaySuggestion());
    case "process_item":
      return call(() => processItem((args?.input as string) || "", (args?.params as any) || {}));
    default:
      throw new Error("Unknown tool");
  }
});