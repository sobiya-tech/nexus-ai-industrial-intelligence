/* ==========================================
   NEXUS AI - API CONNECTION
   Frontend and Flask Backend Integration
========================================== */

const NEXUS_API = {

    BASE_URL: window.location.origin,

    // Common API Request Handler
    async request(endpoint, options = {}) {
        try {

            const response = await fetch(
                `${this.BASE_URL}${endpoint}`,
                options
            );

            const result = await response.json();

            if (!response.ok) {
                throw new Error(
                    result.error || result.message || "API request failed"
                );
            }

            return result;

        } catch (error) {
            console.error("NEXUS API Error:", error);
            throw error;
        }
    },

    // Check Backend Connection
    async checkHealth() {
        return this.request("/api/health");
    },

    // Upload Dataset
    async uploadDataset(file) {
        const formData = new FormData();
        formData.append("file", file);

        return this.request("/api/dataset/upload", {
            method: "POST",
            body: formData
        });
    },

    // Validate Dataset
    async validateDataset(filename) {
        return this.request("/api/dataset/validate", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ filename })
        });
    },

    // Analyze Dataset
    async analyzeDataset(filename) {
        return this.request("/api/dataset/analyze", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ filename })
        });
    },

    // Generate Visualizations
    async visualizeDataset(filename) {
        return this.request("/api/dataset/visualize", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ filename })
        });
    },

    // Get Registered Models
    async getModels() {
        return this.request("/api/models");
    },

    // Generate ML Predictions
    async predict(modelName, inputData) {
        return this.request("/api/models/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                model_name: modelName,
                input_data: inputData
            })
        });
    },

    // Train Failure Prediction Model
    async trainFailureModel(filename, targetColumn) {
        return this.request("/api/models/train/failure", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                filename: filename,
                target_column: targetColumn
            })
        });
    },

    // Train RUL Prediction Model
    async trainRULModel(filename, targetColumn = "RUL") {
        return this.request("/api/models/train/rul", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                filename: filename,
                target_column: targetColumn
            })
        });
    },

    // Train Anomaly Detection Model
    async trainAnomalyModel(filename, contamination = 0.05) {
        return this.request("/api/models/train/anomaly", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                filename: filename,
                contamination: contamination
            })
        });
    },

    // Train Fault Classification Model
    async trainFaultModel(filename, targetColumn = "Fault_Type") {
        return this.request("/api/models/train/fault", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                filename: filename,
                target_column: targetColumn
            })
        });
    },

    // Evaluate Machine Learning Model
    async evaluateModel(taskType, actual, predicted) {
        return this.request("/api/models/evaluate", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                task_type: taskType,
                actual: actual,
                predicted: predicted
            })
        });
    }

};


// Make API Globally Available
window.NEXUS_API = NEXUS_API;

console.log("NEXUS AI API module loaded successfully.");
