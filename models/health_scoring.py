import math


class MachineHealthScorer:

    def __init__(self):

        # --------------------------------
        # SENSOR WEIGHTS
        # --------------------------------

        self.weights = {
            "temperature": 0.30,
            "vibration": 0.30,
            "pressure": 0.20,
            "speed": 0.20
        }

        # --------------------------------
        # SENSOR MAXIMUM LIMITS
        # --------------------------------

        self.thresholds = {
            "temperature": 80.0,
            "vibration": 10.0,
            "pressure": 100.0,
            "speed": 3000.0
        }

        # --------------------------------
        # SENSOR RISK DIRECTIONS
        # --------------------------------

        # True means higher values indicate
        # greater risk.
        #
        # These are illustrative defaults.
        # Actual machine limits must be configured.

        self.risk_directions = {
            "temperature": "higher",
            "vibration": "higher",
            "pressure": "higher",
            "speed": "higher"
        }

    # --------------------------------
    # VALIDATE SENSOR VALUE
    # --------------------------------

    def validate_sensor_value(self, sensor_value):

        try:

            value = float(sensor_value)

        except (TypeError, ValueError):

            raise ValueError(
                "Sensor value must be numeric."
            )

        if not math.isfinite(value):

            raise ValueError(
                "Sensor value must be finite."
            )

        if value < 0:

            raise ValueError(
                "Sensor value cannot be negative."
            )

        return value

    # --------------------------------
    # CALCULATE INDIVIDUAL SENSOR SCORE
    # --------------------------------

    def calculate_sensor_score(
        self,
        sensor_value,
        maximum_value,
        direction="higher"
    ):

        value = self.validate_sensor_value(
            sensor_value
        )

        try:

            maximum = float(maximum_value)

        except (TypeError, ValueError):

            raise ValueError(
                "Maximum value must be numeric."
            )

        if not math.isfinite(maximum) or maximum <= 0:

            raise ValueError(
                "Maximum value must be finite and positive."
            )

        if direction not in ["higher", "lower"]:

            raise ValueError(
                "Direction must be 'higher' or 'lower'."
            )

        if direction == "higher":

            score = 100 - (
                value / maximum * 100
            )

        else:

            score = (
                value / maximum * 100
            )

        return round(
            max(0, min(100, score)),
            2
        )

    # --------------------------------
    # CALCULATE MACHINE HEALTH
    # --------------------------------

    def calculate_health(self, sensor_data):

        if not isinstance(sensor_data, dict):

            raise TypeError(
                "Sensor data must be a dictionary."
            )

        if not sensor_data:

            raise ValueError(
                "Sensor data cannot be empty."
            )

        scores = {}

        weighted_score = 0.0

        total_weight = 0.0

        # Process available sensors
        for sensor, weight in self.weights.items():

            if sensor not in sensor_data:

                continue

            value = self.validate_sensor_value(
                sensor_data[sensor]
            )

            maximum = self.thresholds[sensor]

            direction = self.risk_directions[sensor]

            score = self.calculate_sensor_score(
                value,
                maximum,
                direction
            )

            scores[sensor] = score

            weighted_score += score * weight

            total_weight += weight

        if total_weight == 0:

            raise ValueError(
                "No supported sensor readings provided."
            )

        # Calculate normalized weighted score
        health_score = round(
            weighted_score / total_weight,
            2
        )

        # --------------------------------
        # DETERMINE MACHINE HEALTH STATUS
        # --------------------------------

        if health_score >= 90:

            status = "Excellent"

            risk_level = "Very Low"

        elif health_score >= 75:

            status = "Good"

            risk_level = "Low"

        elif health_score >= 50:

            status = "Warning"

            risk_level = "Moderate"

        else:

            status = "Critical"

            risk_level = "High"

        # --------------------------------
        # GENERATE RECOMMENDATION
        # --------------------------------

        recommendation = self.get_recommendation(
            health_score
        )

        return {

            "health_score": health_score,

            "status": status,

            "risk_level": risk_level,

            "sensor_scores": scores,

            "sensors_analyzed": len(scores),

            "recommendation": recommendation,

            "scoring_method": "Weighted Sensor Health Scoring"

        }

    # --------------------------------
    # MAINTENANCE RECOMMENDATION
    # --------------------------------

    def get_recommendation(self, health_score):

        try:

            score = float(health_score)

        except (TypeError, ValueError):

            raise ValueError(
                "Health score must be numeric."
            )

        if not math.isfinite(score):

            raise ValueError(
                "Health score must be finite."
            )

        if not 0 <= score <= 100:

            raise ValueError(
                "Health score must be between 0 and 100."
            )

        if score >= 90:

            return (
                "Machine condition is healthy. "
                "Continue regular monitoring and scheduled maintenance."
            )

        elif score >= 75:

            return (
                "Machine condition is good. "
                "Schedule a routine inspection."
            )

        elif score >= 50:

            return (
                "Machine health warning detected. "
                "Arrange preventive maintenance and inspect sensor readings."
            )

        else:

            return (
                "Critical machine health condition detected. "
                "Arrange immediate technical inspection."
            )

    # --------------------------------
    # UPDATE SENSOR CONFIGURATION
    # --------------------------------

    def update_sensor_configuration(
        self,
        sensor,
        weight=None,
        maximum_value=None,
        direction=None
    ):

        if sensor not in self.weights:

            raise ValueError(
                f"Unsupported sensor: {sensor}"
            )

        if weight is not None:

            try:

                weight = float(weight)

            except (TypeError, ValueError):

                raise ValueError(
                    "Weight must be numeric."
                )

            if not math.isfinite(weight) or weight <= 0:

                raise ValueError(
                    "Weight must be finite and positive."
                )

            self.weights[sensor] = weight

        if maximum_value is not None:

            try:

                maximum_value = float(maximum_value)

            except (TypeError, ValueError):

                raise ValueError(
                    "Maximum value must be numeric."
                )

            if (
                not math.isfinite(maximum_value)
                or maximum_value <= 0
            ):

                raise ValueError(
                    "Maximum value must be finite and positive."
                )

            self.thresholds[sensor] = maximum_value

        if direction is not None:

            if direction not in ["higher", "lower"]:

                raise ValueError(
                    "Direction must be 'higher' or 'lower'."
                )

            self.risk_directions[sensor] = direction

        return {

            "success": True,

            "sensor": sensor,

            "weight": self.weights[sensor],

            "maximum_value": self.thresholds[sensor],

            "direction": self.risk_directions[sensor]

        }
