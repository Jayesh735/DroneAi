# src/threat_level.py

def calculate_threat_level(weapon_detections, human_detections, zone_detections):
    score = 0
    
    # --- MODIFIED: Rule 1 with nuanced weapon scores ---
    # weapon_detections is now a list of (box, score, weapon_type, color)
    if weapon_detections:
        for _, _, weapon_type, _ in weapon_detections:
            if 'rifle' in weapon_type:
                score += 150
            elif 'pistol' in weapon_type:
                score += 100
            elif 'knife' in weapon_type:
                score += 50
            else: # Generic weapon
                score += 75
    
    # ... (The rest of the rules for zone breaches and human factors remain the same)
    if zone_detections:
        score += 25 * len(zone_detections)

    for _, pose, emotion in human_detections:
        if "Hands Up" in pose:
            score -= 10 # Surrendering might lower the immediate threat
        if "Angry" in emotion or "Fear" in emotion:
            score += 5
            
    # Map score to a threat level
    if score >= 150:
        return ("CRITICAL", score, (0, 0, 255)) # Red
    elif score >= 100:
        return ("HIGH", score, (0, 165, 255)) # Orange
    elif score >= 50:
        return ("MEDIUM", score, (0, 255, 255)) # Yellow
    elif score > 0:
        return ("LOW", score, (255, 255, 0)) # Cyan
    else:
        return ("NO THREAT", score, (0, 255, 0)) # Green