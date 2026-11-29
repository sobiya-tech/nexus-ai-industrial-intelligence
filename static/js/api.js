/**
 * NEXUS AI - API Client
 * Handles communication between frontend and Flask backend.
 */

const NexusAPI = (() => {

    const BASE_URL = window.location.origin;

    // --------------------------------
    // COMMON REQUEST HANDLER
    // --------------------------------

    async function request(endpoint, options = {}) {

        try {

            const response = await fetch(
                `${BASE_URL}${endpoint}`,
                options
            );

            const result = await response.json();

            if (!response.ok || !result.success) {

                throw new Error(
                    result.error || "API request failed."
                );

            }

            return result;

        } catch (error) {

            console.error("NEXUS AI API Error:", error);

            throw error;

        }

    }

    // --------------------------------
    // HEALTH CHECK
    // --------------------------------

    async function healthCheck() {

        return request("/api/health");

    }

    // --------------------------------
    // DATASET UPLOAD
    // --------------------------------

    async function uploadDataset(file) {

        const formData = new FormData();

        formData.append("file", file);

        return request("/api/dataset/upload", {
            method: "POST",
            body: formData
        });

    }

    // --------------------------------
    // DATASET SUMMARY
    // --------------------------------

    async function getDatasetSummary(filename) {

        return request(
            `/api/dataset/summary?filename=${encodeURIComponent(filename)}`
        );

    }

    // --------------------------------
    // DATASET PREVIEW
    // --------------------------------

    async function getDatasetPreview(filename) {

        return request(
            `/api/dataset/preview?filename=${encodeURIComponent(filename)}`
        );

    }

    // --------------------------------
    // DATASET VALIDATION
    // --------------------------------

    async function validateDataset(filename) {

        return request("/api/dataset/validate", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ filename })
        });

    }

    // --------------------------------
    // DATASET ANALYSIS
    // --------------------------------

    async function analyzeDataset(filename) {

        return request("/api/dataset/analyze", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ filename })
        });

    }

    // --------------------------------
    // DATASET VISUALIZATION
    // --------------------------------

    async function visualizeDataset(filename) {

        return request("/api/dataset/visualize", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ filename })
        });

    }

    // --------------------------------
    // MODEL REGISTRY
    // --------------------------------

    async function getModels() {

        return request("/api/models");

    }

    // --------------------------------
    // PUBLIC API
    // --------------------------------

    return {
        healthCheck,
        uploadDataset,
        getDatasetSummary,
        getDatasetPreview,
        validateDataset,
        analyzeDataset,
        visualizeDataset,
        getModels
    };

})();
