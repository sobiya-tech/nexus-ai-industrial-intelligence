class MaintenanceRecommendationEngine:

    def __init__(self):

        self.sensor_thresholds = {
            "temperature": {
                "warning": 70,
                "critical": 85
            },
            "vibration": {
                "warning": 7,
                "critical": 10
            },
            "pressure": {
                "warning": 90,
                "critical": 110
            }
        }

    # --------------------------------
    # ANALYSE SENSOR CONDITIONS
    # --------------------------------

    def analyze_sensors(self, sensor_data):

        alerts = []

        for sensor, thresholds in self.sensor_thresholds.items():

            if sensor not in sensor_data:
                continue

            value = float(sensor_data[sensor])

            if value < 0:
                raise ValueError(
                    f"{sensor} cannot have a negative value."
                )

            if value >= thresholds["critical"]:

                alerts.append({
                    "sensor": sensor,
                    "value": value,
                    "severity": "Critical",
                    "message": (
                        f"{sensor.title()} has exceeded "
                        "the critical threshold."
                    )
                })

            elif value >= thresholds["warning"]:

                alerts.append({
                    "sensor": sensor,
                    "value": value,
                    "severity": "Warning",
                    "message": (
                        f"{sensor.title()} is above "
                        "the normal operating range."
                    )
                })

        return alerts

    # --------------------------------
    # GENERATE MAINTENANCE PLAN
    # --------------------------------

    def generate_recommendations(
        self,
        health_score,
        sensor_data=None,
        rul=None,
        anomaly_detected=False
    ):

        recommendations = []

        alerts = self.analyze_sensors(
            sensor_data or {}
        )

        # Health score recommendations
        if health_score < 50:

            recommendations.append({
                "priority": "Critical",
                "action": "Immediate inspection",
                "description": (
                    "Machine health is critical. "
                    "Arrange an immediate technical inspection."
                )
            })

        elif health_score < 75:

            recommendations.append({
                "priority": "High",
                "action": "Preventive maintenance",
                "description": (
                    "Schedule preventive maintenance "
                    "to reduce equipment failure risk."
                )
            })

        elif health_score < 90:

            recommendations.append({
                "priority": "Medium",
                "action": "Routine inspection",
                "description": (
                    "Inspect machine components "
                    "and continue condition monitoring."
                )
            })

        else:

            recommendations.append({
                "priority": "Low",
                "action": "Continue monitoring",
                "description": (
                    "Machine health is good. "
                    "Continue scheduled maintenance."
                )
            })

        # Sensor-based recommendations
        for alert in alerts:

            recommendations.append({
                "priority": alert["severity"],
                "action": f"Inspect {alert['sensor']}",
                "description": alert["message"]
            })

        # RUL-based recommendations
        if rul is not None:

            rul = float(rul)

            if rul < 0:
                raise ValueError(
                    "RUL cannot be negative."
                )

            if rul <= 10:

                recommendations.append({
                    "priority": "Critical",
                    "action": "Urgent maintenance planning",
                    "description": (
                        "Estimated remaining useful life "
                        "is very low. Arrange maintenance immediately."
                    )
                })

            elif rul <= 30:

                recommendations.append({
                    "priority": "High",
                    "action": "Schedule maintenance",
                    "description": (
                        "Remaining useful life is limited. "
                        "Plan maintenance soon."
                    )
                })

        # Anomaly-based recommendation
        if anomaly_detected:

            recommendations.append({
                "priority": "High",
                "action": "Investigate abnormal behaviour",
                "description": (
                    "Anomaly detection identified unusual "
                    "machine behaviour. Inspect sensor readings."
                )
            })

        return {
            "health_score": health_score,
            "alerts": alerts,
            "recommendations": recommendations,
            "recommendation_count": len(recommendations)
        }
