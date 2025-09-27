// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

// This is the blueprint for our evidence storage system on the blockchain.
contract EvidenceLog {

    // This defines the structure for a single piece of evidence.
    struct Evidence {
        uint256 timestamp;
        string droneID;
        string eventType;
        string eventDetails;
        string imageHash; // The unique digital fingerprint of the image
    }

    // This is our digital filing cabinet. It stores all evidence records.
    mapping(uint256 => Evidence) public evidenceRecords;
    uint256 public evidenceCount;

    // This function is the "public slot" to add new evidence.
    function addEvidence(
        uint256 _timestamp,
        string memory _droneID,
        string memory _eventType,
        string memory _eventDetails,
        string memory _imageHash
    ) public {
        evidenceCount++; // Go to the next file number
        // Store the new evidence in our filing cabinet
        evidenceRecords[evidenceCount] = Evidence(
            _timestamp,
            _droneID,
            _eventType,
            _eventDetails,
            _imageHash
        );
    }
}