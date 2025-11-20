*Smart Prescription AI*
AI-Powered Prescription Reading, Drug Interaction Detection, and Blockchain-Based Prescription Verification
This project provides an AI engine that reads doctors’ handwritten prescriptions, extracts the medicines, checks for dangerous drug–drug interactions, verifies prescription authenticity using Ethereum blockchain, and retrieves patient medication history from AWS DynamoDB to prevent overdose or misuse.
Designed for hackathons requiring AI + AWS + Blockchain collaboration.

1. Project Architecture Overview
User uploads prescription image → AI extracts medicine names → AWS fetches previous medication history → Blockchain verifies prescription authenticity → AI returns warnings if needed.

1. app.py
This is the main API server (FastAPI).
It exposes endpoints used by:
AWS frontend/mobile UI
Blockchain validation requester
Any client app
Endpoints:
Endpoint	Purpose
POST /analyze_prescription	Uploads a prescription image → returns detected medicines + interaction checks
POST /verify_prescription	Confirms whether prescription hash matches blockchain records
GET /user/history/{user_id}	AWS DynamoDB lookup for medication usage

AWS will deploy this file as the main backend service.

2. ai_engine.py
This file contains all AI logic, including:
Handwriting recognition (OCR)
Text cleaning and normalization
Medicine name extraction
Drug–drug interaction detection engine
Interaction notification logic
This is where the AI "brains" live.
no need to modify this file.
They only call the outputs.

3. pipeline.py
This is the integration orchestration layer.
It connects AI → AWS → Ethereum using:
boto3 for DynamoDB
web3.py for Ethereum smart contract
Drug interaction logic from AI engine
Responsibilities inside this file:
Send extracted medicine list to AWS DynamoDB
Fetch previous 14-day patient medication record from AWS
Call Ethereum blockchain functions:
check prescription hash
confirm doctor signature
Pass all results to app.py

4. drug_dictionary.txt
Contains the drug database used to match extracted text.
Can be extended to thousands of medicines.
