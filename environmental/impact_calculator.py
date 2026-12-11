
def calculate_environmental_indicators(
    old_percentage,
    new_percentage,
    lost_pixels,
    gained_pixels,
    weather=None
):
    """
    Calculate environmental indicators using greenery changes only.

    Weather is optional and intentionally not used.
    All environmental interpretations are based on satellite-derived
    vegetation estimates, not direct environmental measurements.
    """

    # 1. Calculate greenery change in percentage points
    greenery_change = new_percentage - old_percentage

    # 2. Calculate relative percentage change
    if old_percentage > 0:
        relative_change = (
            (new_percentage - old_percentage)
            / old_percentage
        ) * 100
    else:
        relative_change = None

    # 3. Determine vegetation status
    if greenery_change > 0:
        status = "Increase"
    elif greenery_change < 0:
        status = "Decrease"
    else:
        status = "No change"

    # 4. Vegetation interpretation
    if greenery_change < 0:
        interpretation = (
            "Vegetation cover has decreased. "
            "This may reduce local shade and "
            "evapotranspiration potential."
        )

    elif greenery_change > 0:
        interpretation = (
            "Vegetation cover has increased. "
            "This may improve local shade and "
            "evapotranspiration potential."
        )

    else:
        interpretation = (
            "No net change in vegetation cover "
            "was detected."
        )

    # 5. Return environmental indicators
    return {
        "old_greenery": old_percentage,
        "new_greenery": new_percentage,
        "greenery_change": round(greenery_change, 2),
        "relative_change": (
            round(relative_change, 2)
            if relative_change is not None else None
        ),
        "vegetation_status": status,
        "lost_pixels": int(lost_pixels),
        "gained_pixels": int(gained_pixels),

        # Weather data is not used in this project.
        "temperature": None,
        "temperature_context": "Not available",
        "humidity": None,
        "rainfall": None,
        "wind_speed": None,

        "interpretation": interpretation
    }
