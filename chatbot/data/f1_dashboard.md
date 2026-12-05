# F1 Telemetry Dashboard

## Overview
An interactive Formula 1 telemetry dashboard built using Python, FastAPI, JavaScript, and Tailwind CSS.

This is an individual F1 data engineering and visualization project. It allows users to explore historical race sessions through interactive circuit maps, driver positions, leaderboards, and telemetry charts.

## Technology Stack
- Python
- FastAPI
- Pandas
- NumPy
- JavaScript
- Tailwind CSS
- OpenF1 API
- Vercel

## System Architecture
The application uses a two-stage architecture.

### 1. Data Build Pipeline
- Retrieves historical race information from OpenF1.
- Processes telemetry and circuit location data using Pandas.
- Compresses datasets into gzip files.
- Prebuilds race data instead of relying on API requests during individual page views.

### 2. Runtime Server
- Uses FastAPI to serve cached race data.
- Provides endpoints for race information and telemetry.
- Avoids making fresh OpenF1 requests for every page view.

## Data Processing and Performance
- Processes more than 1.9 million telemetry samples.
- Processes approximately 958,000 circuit location points.
- Compresses data into datasets of approximately 3 MB per race.
- Achieves approximately 1.29 ms cached race loading.
- Telemetry API responses average approximately 243 ms.

## Interactive Features
- Animated driver positions on circuit maps.
- Interactive driver selection.
- Historical race leaderboard.
- Driver speed, throttle, and brake telemetry charts.
- Lap times, intervals, results, and tire information.
- Playback speeds from 0.5x to 60x.
- Two-minute telemetry chunk prefetching.
- Interpolation between telemetry samples for smooth playback.

## Data Automation
- Uses GitHub Actions for scheduled data refreshes.
- Validates required files before removing older datasets.
- Stores prebuilt race data for deployment.

## Deployment
Deployed using Vercel.

## Engineering Challenges
The project addresses OpenF1 API rate limits and live-session access restrictions by separating data collection from runtime delivery.

This allows the application to serve prebuilt race data without depending on OpenF1 for every user request.

## Project Boundaries
This project is separate from Lexie's 8bit software engineering experience.

The F1 dashboard does not represent work completed as part of the 8bit engineering team. Its architecture, data processing, performance measurements, and deployment describe the F1 dashboard specifically.
