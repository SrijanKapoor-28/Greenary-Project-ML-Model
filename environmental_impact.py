"""Qualitative environmental interpretation of detected greenery changes.

This module deliberately avoids estimating tonnes of CO2, temperature change,
or water volume because the current pipeline does not measure those quantities.
"""

def analyze_environmental_impact(old_greenery, new_greenery,
                                  gained_pixels=0, lost_pixels=0):
    """Return cautious, rule-based environmental explanations.

    Greenery percentages are percentage points of the analyzed image area.
    A 0.5 percentage-point deadband avoids over-interpreting tiny differences.
    """
    old_value = float(old_greenery)
    new_value = float(new_greenery)
    difference = new_value - old_value
    gained = int(gained_pixels)
    lost = int(lost_pixels)

    if difference > 0.5:
        direction = "increase"
        headline = "Potentially positive environmental change"
        summary = (
            f"Detected greenery increased by {difference:.2f} percentage points. "
            "If this represents real vegetation growth, it may improve local "
            "cooling, carbon storage potential, habitat and rainwater infiltration."
        )
        indicators = [
            {
                "name": "Carbon sequestration potential",
                "status": "Potential benefit",
                "detail": "More vegetation can store more carbon as it grows. Actual carbon storage depends on vegetation type, size, age and health."
            },
            {
                "name": "Local temperature regulation",
                "status": "Potential benefit",
                "detail": "Additional tree canopy and vegetation can provide shade and evaporative cooling, although the effect depends on vegetation structure and local weather."
            },
            {
                "name": "Rainwater infiltration",
                "status": "Potential benefit",
                "detail": "Vegetated and permeable ground can help water soak into soil and reduce surface runoff. Soil type and drainage also matter."
            },
            {
                "name": "Biodiversity and habitat",
                "status": "Potential benefit",
                "detail": "More or better-connected vegetation may create habitat and food sources. A greenery mask cannot identify species or habitat quality."
            },
            {
                "name": "Air-quality support",
                "status": "Potential benefit",
                "detail": "Some vegetation can capture airborne particles and influence local air quality; the effect varies by plant type, placement and pollution conditions."
            },
        ]
        recommendations = [
            "Protect the newly detected green areas and avoid unnecessary clearing.",
            "Prioritize native, diverse vegetation rather than relying only on a higher greenery percentage.",
            "Verify the change with imagery from comparable seasons and similar resolution."
        ]
    elif difference < -0.5:
        direction = "decrease"
        headline = "Potential environmental concern"
        summary = (
            f"Detected greenery decreased by {abs(difference):.2f} percentage points. "
            "If this represents real vegetation loss, it may reduce local cooling, "
            "carbon storage potential, habitat and rainwater infiltration."
        )
        indicators = [
            {
                "name": "Carbon sequestration potential",
                "status": "Potential concern",
                "detail": "Loss of vegetation can reduce future carbon storage and, where biomass is removed or burned, may release stored carbon. This image comparison does not measure emissions."
            },
            {
                "name": "Local temperature regulation",
                "status": "Potential concern",
                "detail": "Reduced tree cover can mean less shade and evaporative cooling, potentially increasing local heat exposure."
            },
            {
                "name": "Rainwater infiltration",
                "status": "Potential concern",
                "detail": "If vegetation loss is accompanied by exposed or paved ground, runoff may increase and infiltration may decrease. The surface material is not measured here."
            },
            {
                "name": "Biodiversity and habitat",
                "status": "Potential concern",
                "detail": "Vegetation loss or fragmentation may reduce available habitat and food sources for local wildlife."
            },
            {
                "name": "Air-quality support",
                "status": "Potential concern",
                "detail": "Reduced vegetation may reduce some local particle-capture and air-quality benefits. It does not directly measure air pollution."
            },
        ]
        recommendations = [
            "Inspect the red loss areas in the vegetation-change overlay to identify where changes occurred.",
            "Prioritize protecting remaining mature trees and restoring suitable lost green areas.",
            "Check whether the detected loss is due to actual clearing, seasonal variation, shadows or image differences."
        ]
    else:
        direction = "stable"
        headline = "No significant greenery change detected"
        summary = (
            f"The measured difference is {difference:+.2f} percentage points, "
            "which is within the analyzer's ±0.5 percentage-point interpretation "
            "band. This does not prove that environmental conditions stayed unchanged."
        )
        indicators = [
            {
                "name": "Carbon sequestration potential",
                "status": "No clear direction",
                "detail": "The imagery does not show a meaningful net greenery change; carbon storage was not measured."
            },
            {
                "name": "Local temperature regulation",
                "status": "No clear direction",
                "detail": "No meaningful net greenery change was detected. Local temperature also depends on built surfaces, weather and shade."
            },
            {
                "name": "Rainwater infiltration",
                "status": "No clear direction",
                "detail": "The comparison does not establish a meaningful change in vegetation cover or actual soil infiltration."
            },
            {
                "name": "Biodiversity and habitat",
                "status": "No clear direction",
                "detail": "A similar greenery percentage does not guarantee unchanged habitat quality, species or connectivity."
            },
            {
                "name": "Air-quality support",
                "status": "No clear direction",
                "detail": "The imagery does not measure pollutant concentrations or establish a change in air quality."
            },
        ]
        recommendations = [
            "Continue monitoring the location using comparable satellite images.",
            "Check the change overlay for localized gains and losses that may cancel out in the overall percentage.",
            "Use field observations or additional environmental data for a more complete assessment."
        ]

    return {
        "direction": direction,
        "headline": headline,
        "summary": summary,
        "difference_percentage_points": round(difference, 2),
        "gained_pixels": gained,
        "lost_pixels": lost,
        "indicators": indicators,
        "recommendations": recommendations,
        "limitations": (
            "These are qualitative possibilities inferred from detected vegetation-cover change, "
            "not direct environmental measurements. The current model does not calculate CO2 "
            "tonnes, temperature change, water volume, biodiversity or air-pollution levels. "
            "Segmentation, season, shadows, image resolution and alignment can affect results."
        )
    }
