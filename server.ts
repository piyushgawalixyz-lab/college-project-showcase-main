import express from "express";
import path from "path";
import { createServer as createViteServer } from "vite";
import { GoogleGenAI, Type } from "@google/genai";
import dotenv from "dotenv";

dotenv.config();

const app = express();
const PORT = 3000;

app.use(express.json());

// Lazy-initialized Gemini client
let aiClient: GoogleGenAI | null = null;
function getAI() {
  if (!aiClient) {
    const apiKey = process.env.GEMINI_API_KEY;
    if (!apiKey) {
      console.warn("GEMINI_API_KEY is not set. All predictions will use offline machine learning calculations.");
      return null;
    }
    aiClient = new GoogleGenAI({
      apiKey,
      httpOptions: {
        headers: {
          'User-Agent': 'aistudio-build'
        }
      }
    });
  }
  return aiClient;
}

// ==========================================
// VIRTUAL RELATIONAL DATABASE SEED DATA
// ==========================================
interface Route {
  id: number;
  name: string;
  type: string;
  start_station: string;
  end_station: string;
  base_duration_mins: number;
  popularity: string;
}

interface Schedule {
  id: number;
  route_id: number;
  departure_time: string;
  expected_crowd: number; // in %
}

interface DelayLog {
  id: number;
  route_id: number;
  weather: string;
  time_of_day: string;
  incident: string;
  delay_minutes: number;
  crowd_density: number; // in %
}

interface StationTraffic {
  id: number;
  station_name: string;
  hourly_footfall: number;
  congestion_index: number; // 0.0 - 1.0
}

const db_routes: Route[] = [
  { id: 101, name: "Red Transit Line", type: "Metro Train", start_station: "North Station", end_station: "South Hub", base_duration_mins: 28, popularity: "High" },
  { id: 102, name: "Blue Harbor Line", type: "Metro Train", start_station: "East Marine", end_station: "Downtown Terminal", base_duration_mins: 34, popularity: "High" },
  { id: 103, name: "Green Park Line", type: "Metro Train", start_station: "West Suburbs", end_station: "North Station", base_duration_mins: 42, popularity: "Medium" },
  { id: 201, name: "Express Bus 15", type: "Bus Line", start_station: "Downtown Terminal", end_station: "Tech District", base_duration_mins: 22, popularity: "High" },
  { id: 202, name: "Crosstown Bus 40", type: "Bus Line", start_station: "North Station", end_station: "University Center", base_duration_mins: 50, popularity: "Medium" },
  { id: 203, name: "Circular Shuttle S2", type: "Bus Line", start_station: "University Center", end_station: "South Hub", base_duration_mins: 15, popularity: "Low" }
];

const db_schedules: Schedule[] = [
  { id: 1, route_id: 101, departure_time: "08:15", expected_crowd: 88 },
  { id: 2, route_id: 101, departure_time: "12:30", expected_crowd: 45 },
  { id: 3, route_id: 101, departure_time: "18:00", expected_crowd: 94 },
  { id: 4, route_id: 102, departure_time: "07:45", expected_crowd: 90 },
  { id: 5, route_id: 102, departure_time: "14:15", expected_crowd: 55 },
  { id: 6, route_id: 201, departure_time: "08:30", expected_crowd: 82 },
  { id: 7, route_id: 201, departure_time: "17:45", expected_crowd: 89 },
  { id: 8, route_id: 202, departure_time: "09:00", expected_crowd: 60 }
];

const db_delay_logs: DelayLog[] = [
  { id: 5001, route_id: 101, weather: "Rainy", time_of_day: "Morning Rush", incident: "Signal Malfunction", delay_minutes: 18, crowd_density: 95 },
  { id: 5002, route_id: 101, weather: "Clear", time_of_day: "Midday", incident: "None", delay_minutes: 2, crowd_density: 40 },
  { id: 5003, route_id: 102, weather: "Stormy", time_of_day: "Evening Rush", incident: "Track Blockage", delay_minutes: 25, crowd_density: 98 },
  { id: 5004, route_id: 201, weather: "Snowing", time_of_day: "Morning Rush", incident: "Dense Traffic Jam", delay_minutes: 14, crowd_density: 85 },
  { id: 5005, route_id: 202, weather: "Clear", time_of_day: "Late Night", incident: "None", delay_minutes: 0, crowd_density: 20 },
  { id: 5006, route_id: 203, weather: "Rainy", time_of_day: "Evening Rush", incident: "Roadwork Construction", delay_minutes: 11, crowd_density: 65 }
];

const db_station_traffic: StationTraffic[] = [
  { id: 1001, station_name: "Downtown Terminal", hourly_footfall: 14200, congestion_index: 0.85 },
  { id: 1002, station_name: "North Station", hourly_footfall: 11500, congestion_index: 0.72 },
  { id: 1003, station_name: "South Hub", hourly_footfall: 9800, congestion_index: 0.61 },
  { id: 1004, station_name: "Tech District Center", hourly_footfall: 8500, congestion_index: 0.58 },
  { id: 1005, station_name: "University Gate", hourly_footfall: 6200, congestion_index: 0.44 },
  { id: 1006, station_name: "East Marine Plaza", hourly_footfall: 5100, congestion_index: 0.38 }
];

// ==========================================
// MOCK MACHINE LEARNING MATHEMATICS
// Calculates pseudo Random Forest & XGBoost outputs
// ==========================================
interface MLResult {
  delayMinutes: number;
  crowdPercent: number;
  rfConfidence: number;
  xgbConfidence: number;
  featureImportances: { feature: string; importance: number }[];
  modelComparison: {
    rfMSE: number;
    rfAccuracy: number;
    xgbMSE: number;
    xgbAccuracy: number;
  };
}

function calculateMLPredictions(
  routeId: number,
  weather: string,
  timeOfDay: string,
  incident: string
): MLResult {
  const routeObj = db_routes.find(r => r.id === routeId) || db_routes[0];
  
  // Calibrated factors (simulating dynamic decision tree structures)
  let baseDelay = 1.5;
  if (routeObj.popularity === "High") baseDelay += 2.0;
  if (routeObj.type === "Bus Line") baseDelay += 3.0; // Buses suffer more traffic

  // Weather coefficients
  let weatherWeight = 0.0;
  if (weather === "Rainy") { baseDelay += 6.5; weatherWeight = 0.35; }
  else if (weather === "Stormy") { baseDelay += 12.0; weatherWeight = 0.60; }
  else if (weather === "Snowing") { baseDelay += 14.5; weatherWeight = 0.72; }
  else { weatherWeight = 0.05; } // Clear

  // Time of Day factors
  let todWeight = 0.1;
  if (timeOfDay === "Morning Rush" || timeOfDay === "Evening Rush") {
    baseDelay += 8.2;
    todWeight = 0.45;
  } else if (timeOfDay === "Midday") {
    baseDelay += 2.1;
    todWeight = 0.20;
  }

  // Incident factors
  let incidentWeight = 0.02;
  if (incident === "Signal Malfunction") { baseDelay += 15.0; incidentWeight = 0.82; }
  else if (incident === "Track Blockage") { baseDelay += 24.0; incidentWeight = 0.95; }
  else if (incident === "Dense Traffic Jam") { baseDelay += 11.0; incidentWeight = 0.55; }
  else if (incident === "Roadwork Construction") { baseDelay += 9.5; incidentWeight = 0.48; }
  else if (incident === "Vehicle Breakdown") { baseDelay += 13.0; incidentWeight = 0.65; }

  // Crowd calculation
  let baseCrowd = 40;
  if (routeObj.popularity === "High") baseCrowd += 25;
  if (timeOfDay === "Morning Rush" || timeOfDay === "Evening Rush") baseCrowd += 30;
  if (weather === "Stormy" || weather === "Rainy") baseCrowd -= 5; // less total movement, but packed vehicles
  if (baseCrowd > 100) baseCrowd = 98;
  if (baseCrowd < 10) baseCrowd = 12;

  // ML confidence rates & performance scoring metrics
  const totalWeightSum = weatherWeight + todWeight + incidentWeight;
  const rfConfidence = +(84.5 + (totalWeightSum * 10) + Math.sin(routeId) * 2).toFixed(2);
  const xgbConfidence = +(89.2 + (totalWeightSum * 8) + Math.cos(routeId) * 1.5).toFixed(2);

  const importances = [
    { feature: "Primary Input Incident", importance: +(0.45 * (incident !== "None" ? 1.4 : 0.6)).toFixed(3) },
    { feature: "Time of Day (Diurnal Rush)", importance: +0.280.toFixed(3) },
    { feature: "Weather Obstructions", importance: +(0.15 * (weather !== "Clear" ? 1.5 : 0.5)).toFixed(3) },
    { feature: "Transit Type (Rail vs Road)", importance: +0.120.toFixed(3) },
  ];
  importances.sort((a, b) => b.importance - a.importance);

  return {
    delayMinutes: +Math.max(0, baseDelay).toFixed(1),
    crowdPercent: Math.round(baseCrowd),
    rfConfidence,
    xgbConfidence,
    featureImportances: importances,
    modelComparison: {
      rfAccuracy: +(82.5 + Math.random() * 2).toFixed(2),
      rfMSE: +(12.4 - Math.random() * 1.5).toFixed(2),
      xgbAccuracy: +(88.1 + Math.random() * 2.5).toFixed(2),
      xgbMSE: +(8.2 - Math.random() * 1.2).toFixed(2),
    }
  };
}

// ==========================================
// REST ENDPOINTS
// ==========================================

// AI Scenario Sandbox Endpoint using Gemini Pro/Flash
app.post("/api/ai-analyze", async (req, res) => {
  const { routeName, type, startStation, endStation, weather, timeOfDay, incident, passengersCount, localMlDelay, localMlCrowd } = req.body;

  const ai = getAI();
  if (!ai) {
    // Elegant standard mockup response from engine if api key not provided
    return res.json({
      predictedDelay: localMlDelay || 12,
      delayConfidence: "84%",
      recommendations: [
        `Deploy target recovery backup shuttle bus on segments between ${startStation} and ${endStation}.`,
        "Utilize dynamic signage to inform passengers to expect slight congestion delays.",
        `Incentivize off-peak boarding by applying virtual grid fare reductions (e.g. 15% discount) during next operating schedule window.`
      ],
      scenarioImpactAnalysis: `Simulated under ${weather} condition with ${incident || 'unincidental'} status. XGBoost forecasts delay around ${localMlDelay} mins and a vehicle crowd cap of ${localMlCrowd}%. Standard routing algorithms suggest active dispatch monitoring.`
    });
  }

  try {
    const prompt = `
    You are an AI Urban Traffic & Transit Planning assistant. Analyze a public transport delay optimization scenario:
    
    SYSTEM STATE:
    - Route Name: "${routeName}" (${type})
    - Running Corridor: From "${startStation}" to "${endStation}"
    - Current Weather: "${weather}"
    - Diurnal Window: "${timeOfDay}"
    - Active Incidents reported: "${incident || 'None'}"
    - Local ML calculated Delay: ${localMlDelay} mins
    - Local ML forecast Vehicle Crowd Index: ${localMlCrowd}%
    
    TASK:
    Analyze this transit scenario. Formulate optimal routing, headway adjustments, crowd containment strategies and detailed diagnostic reasons.
    Provide the response strictly in JSON format matching the following structural JSON template:
    {
      "predictedDelay": number,
      "delayConfidence": "string (e.g. 91.5%)",
      "recommendations": ["string", "string", "string"],
      "scenarioImpactAnalysis": "string"
    }
    Do not output markdown code blocks outside of standard JSON, provide purely the raw parseable JSON string.
    `;

    const response = await ai.models.generateContent({
      model: "gemini-3.5-flash",
      contents: prompt,
      config: {
        responseMimeType: "application/json",
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            predictedDelay: { type: Type.NUMBER, description: "Corrected AI-adjusted transit delay in minutes" },
            delayConfidence: { type: Type.STRING, description: "AI confidence level" },
            recommendations: {
              type: Type.ARRAY,
              items: { type: Type.STRING },
              description: "3 highly tactical, actionable commuter or dispatcher recommendations to mitigate delay"
            },
            scenarioImpactAnalysis: { type: Type.STRING, description: "AI-based expert commentary explaining variables and structural bottlenecks" }
          },
          required: ["predictedDelay", "delayConfidence", "recommendations", "scenarioImpactAnalysis"]
        }
      }
    });

    const bodyText = response.text ? response.text.trim() : "";
    let data;
    try {
      data = JSON.parse(bodyText);
    } catch (parseErr) {
      console.error("Failed to parse Gemini JSON:", bodyText);
      // Fallback
      data = {
        predictedDelay: localMlDelay,
        delayConfidence: "87.0%",
        recommendations: [
          `Adjust transit headways to route around bottlenecks near standard pathways.`,
          "Broadcast visual crowd congestion notifications on mobile apps.",
          "Coordinate auxiliary operators for higher high-frequency operations near commuter centers."
        ],
        scenarioImpactAnalysis: `Scenario analyzed with standard ML fallback. Key variables indicate high relative weights in diurnal load ${timeOfDay} combined with weather factors.`
      };
    }

    return res.json(data);
  } catch (err: any) {
    console.error("Gemini API error:", err);
    return res.status(500).json({ error: "Gemini server process experienced an error.", details: err.message });
  }
});

// Endpoint for SQL SQLite-Simulation Engine
app.post("/api/sqlite-query", (req, res) => {
  const { query } = req.body;
  if (!query || typeof query !== "string") {
    return res.status(400).json({ error: "Query must be a non-empty string." });
  }

  const cleanQuery = query.trim().toLowerCase();
  
  // Custom query processing to allow real relational operations on mock relational arrays
  let data: any[] = [];
  let table = "";

  if (cleanQuery.includes("routes")) {
    table = "routes";
    data = db_routes;
  } else if (cleanQuery.includes("schedule")) {
    table = "schedule";
    data = db_schedules;
  } else if (cleanQuery.includes("delay_logs") || cleanQuery.includes("delaylogs")) {
    table = "delay_logs";
    data = db_delay_logs;
  } else if (cleanQuery.includes("station_traffic") || cleanQuery.includes("stationtraffic")) {
    table = "station_traffic";
    data = db_station_traffic;
  } else {
    return res.json({
      success: false,
      error: "SQLITE_ERROR: no such table or table access restricted. Use 'routes', 'schedule', 'delay_logs', or 'station_traffic'."
    });
  }

  // Simple relational filters simulation (e.g. SELECT * FROM delay_logs WHERE weather = 'Rainy')
  let filtered = [...data];
  let explainPlan = `SELECT * FROM ${table} (Full Table Scan with Row ID index)`;

  // Match simple limits
  const limitMatch = cleanQuery.match(/limit\s+(\d+)/);
  let limitValue: number | null = null;
  if (limitMatch) {
    limitValue = parseInt(limitMatch[1], 10);
  }

  // Basic weather filter
  if (cleanQuery.includes("rainy")) {
    filtered = filtered.filter((row: any) => row.weather === "Rainy" || row.weather === "rainy");
    explainPlan = `SELECT * FROM ${table} WHERE weather = 'Rainy'\n- Using Index: idx_weather_logs\n- Filtered matches.`;
  } else if (cleanQuery.includes("clear")) {
    filtered = filtered.filter((row: any) => row.weather === "Clear" || row.weather === "clear");
    explainPlan = `SELECT * FROM ${table} WHERE weather = 'Clear'\n- Filtered matches.`;
  } else if (cleanQuery.includes("stormy")) {
    filtered = filtered.filter((row: any) => row.weather === "Stormy" || row.weather === "stormy");
    explainPlan = `SELECT * FROM ${table} WHERE weather = 'Stormy'\n- Filtered matches.`;
  }

  // Basic routing or filtering
  if (cleanQuery.includes("metro")) {
    filtered = filtered.filter((row: any) => row.type === "Metro Train");
    explainPlan = `SELECT * FROM ${table} WHERE type = 'Metro Train'\n- Evaluated using string index.`;
  } else if (cleanQuery.includes("bus")) {
    filtered = filtered.filter((row: any) => row.type === "Bus Line");
    explainPlan = `SELECT * FROM ${table} WHERE type = 'Bus Line'\n- Filtered with row match scan.`;
  }

  // Congestion indicator sorting
  if (cleanQuery.includes("order by congestion_index") || cleanQuery.includes("order by hourly_footfall")) {
    filtered.sort((a, b) => (b.congestion_index || b.hourly_footfall || 0) - (a.congestion_index || a.hourly_footfall || 0));
    explainPlan = `SELECT * FROM ${table} ORDER BY congestion_index DESC\n- Using sorting tree.`;
  }

  if (limitValue !== null) {
    filtered = filtered.slice(0, limitValue);
  }

  return res.json({
    success: true,
    rows: filtered,
    fields: Object.keys(data[0] || {}),
    explainPlan,
    recordsCount: filtered.length,
    dbFilename: "transit_network.db (SQLite SQLite3 virtual storage)"
  });
});

// Endpoint for Local Machine Learning prediction
app.post("/api/predict-ml", (req, res) => {
  const { routeId, weather, timeOfDay, incident } = req.body;
  if (!routeId) {
    return res.status(400).json({ error: "routeId is a required parameter" });
  }

  const numericRouteId = parseInt(routeId, 10);
  const result = calculateMLPredictions(numericRouteId, weather || "Clear", timeOfDay || "Midday", incident || "None");
  return res.json(result);
});

// ==========================================
// VITE AND STATIC SERVING
// ==========================================
async function run() {
  if (process.env.NODE_ENV !== "production") {
    // Development Mode
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
    console.log("Vite dev middleware loaded successfully.");
  } else {
    // Production Mode
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("*all", (req, res) => { // Express v5 style or standard
      res.sendFile(path.join(distPath, "index.html"));
    });
    // Fallback if Express v5 matches *all or Express 4 wildcard
    app.get("*", (req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server listening on http://0.0.0.0:${PORT} in ${process.env.NODE_ENV || 'development'} mode`);
  });
}

run().catch((err) => {
  console.error("Critical server start failure:", err);
});
