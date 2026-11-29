/* ==========================================
   NEXUS AI - API CONNECTION
   Frontend and Flask Backend Integration
========================================== */

const NEXUS_API = {
    BASE_URL: window.location.origin,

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

    // Check backend connection
    async checkHealth() {
        return this.request("/api/health");
    },

    // Upload CSV or Excel dataset
    async uploadDataset(file) {
        const formData = new FormData();
        formData.append("file", file);

        return this.request("/api/dataset/upload", {
            method: "POST",
            body: formData
        });
    },

    // Validate uploaded dataset
    async validateDataset(filename) {
        return this.request("/api/dataset/validate", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ filename })
        });
    },

    // Analyze dataset
    async analyzeDataset(filename) {
        return this.request("/api/dataset/analyze", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ filename })
        });
    },

    // Generate visualizations
    async visualizeDataset(filename) {
        return this.request("/api/dataset/visualize", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ filename })
        });
    },

    // Get trained models
    async getModels() {
        return this.request("/api/models");
    }
};

// Make API available to other JavaScript files
window.NEXUS_API = NEXUS_API;

console.log("NEXUS AI API module loaded.");
