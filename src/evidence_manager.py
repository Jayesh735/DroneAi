# src/evidence_manager.py

import cv2
import os
import hashlib
import json
import uuid
from datetime import datetime

# --- Configuration ---
EVIDENCE_DIR = "evidence_captures"
DRONE_ID = "Drone-Alpha-007" # Assign a static ID for this drone
os.makedirs(EVIDENCE_DIR, exist_ok=True)

def _calculate_hash(file_path):
    """Calculates the SHA-256 hash of a file."""
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        # Read and update hash in chunks to handle large files
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()

def _send_to_blockchain(metadata):
    """
    *** SIMULATED BLOCKCHAIN CONNECTOR ***
    In a real application, this function would use a library like Web3.py 
    to connect to a blockchain node and submit a transaction.
    For now, it just prints the metadata and returns a fake transaction ID.
    """
    print("\n--- [BLOCKCHAIN] ---")
    print("Submitting new event to the blockchain...")
    print(json.dumps(metadata, indent=2))
    
    # Simulate a transaction hash being returned
    simulated_tx_id = f"0x{hashlib.sha256(json.dumps(metadata).encode()).hexdigest()[:32]}..."
    print(f"Success! Transaction ID: {simulated_tx_id}")
    print("--- [END BLOCKCHAIN] ---\n")
    return simulated_tx_id

def log_event(frame, event_type, event_details):
    """
    Main function to log a detected event. It saves the frame,
    hashes it, assembles the metadata, and sends it to the blockchain.
    """
    try:
        # 1. Save the image evidence
        timestamp = datetime.utcnow()
        timestamp_str = timestamp.strftime("%Y%m%d_%H%M%S_%f")
        image_filename = f"{timestamp_str}_{event_type}.jpg"
        image_path = os.path.join(EVIDENCE_DIR, image_filename)
        
        cv2.imwrite(image_path, frame)
        print(f"Event captured. Evidence saved to: {image_path}")

        # 2. Calculate the hash of the saved image
        image_hash = _calculate_hash(image_path)

        # 3. Assemble the metadata packet
        metadata = {
            "eventID": str(uuid.uuid4()),
            "timestamp": timestamp.isoformat() + "Z", # ISO 8601 format
            "droneID": DRONE_ID,
            "location": {
                "latitude": 19.0760, # Placeholder GPS data
                "longitude": 72.8777
            },
            "eventType": event_type,
            "eventDetails": event_details,
            "imageHash": image_hash,
            "imagePath": image_path
        }

        # 4. Send the metadata to the blockchain
        transaction_id = _send_to_blockchain(metadata)
        return transaction_id

    except Exception as e:
        print(f"Error in evidence logging: {e}")
        return None