class MachineHealthScorer:

    def __init__(self):

        self.weights = {
            "temperature": 0.30,
            "vibration": 0.30,
            "pressure": 0.20,
            "speed": 0.20
        }

        self.thresholds = {
            "temperature": 80,
            "vibration": 10,
            "pressure": 100,
            "speed": 3000
        }

    # --------------------------------
    # CALCULATE INDIVIDUAL SENSOR SCORE
    # --------------------------------

    def calculate_sensor_score(
        self,
        sensor_value,
        maximum_value
    ):

        if sensor_value is None:
            raise ValueError("Sensor value is required.")

        if maximum_value <= 0:
            raise ValueError("Maximum value must be positive.")

        if sensor_value < 0:
            raise ValueError("Sensor value cannot be negative.")

        score = 100 - (
            sensor_value / maximum_value * 100
        )

        return round(
            max(0, min(100, score)),
            2
        )

    # --------------------------------
    # MACHINE HEALTH SCORE
    # --------------------------------

    def calculate_health(self, sensor_data):

        scores = {}

        total_weight = 0

        weighted_score = 0

        for sensor, weight in self.weights.items():

            if sensor not in sensor_data:
                continue

            value = float(sensor_data[sensor])

            maximum = self.thresholds[sensor]

            score = self.calculate_sensor_score(
                value,
                maximum
            )

            scores[sensor] = score

            weighted_score += score * weight

            total_weight += weight

        if total_weight == 0:

            raise ValueError(
                "No valid sensor readings provided."
            )

        health_score = round(
            weighted_score / total_weight,
            2
        )

        # Health status
        if health_score >= 90:

            status = "Excellent"

        elif health_score >= 75:

            status = "Good"

        elif health_score >= 50:

            status = "Warning"

        else:

            status = "Critical"

        return {
            "health_score": health_score,
            "status": status,
            "sensor_scores": scores
        }

    # --------------------------------
    # MAINTENANCE RECOMMENDATION
    # --------------------------------

    def get_recommendation(self, health_score):

        if health_score >= 90:

            return "Machine condition is healthy. Continue regular monitoring."

        elif health_score >= 75:

            return "Machine is operating normally. Schedule routine inspection."

        elif health_score >= 50:

            return "Warning detected. Arrange preventive maintenance."

        else:

            return "Critical condition detected. Immediate inspection is recommended."
