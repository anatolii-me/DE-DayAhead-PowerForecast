# Tasks

## In Progress

### Energy Load Model
- [ ] Prepare an initial dataset for training, based on calendar features and temperature

---

## Future Plans

### Offshore Wind Model
- [ ] Test half-life weighting by day
- [ ] Incorporate baseline metrics for onshore wind and solar, along with projected load (when ready), into the data sources to gain insight into the expected saturation of the entire grid. This could help mitigate the issue of overestimating offshore wind forecasts.
- [ ] Try to obtain reliable data on scheduled wind farm outages—information that was historically available up until 12:00 Berlin time on the day prior (D-1).

### General
- [ ] Full development cycle for an onshore wind model
- [ ] Full development cycle for a solar model
- [ ] Full development cycle for a price model
- [ ] Update and expand project documentation (README.md, architecture.md, etc.)

---

## Completed

### Electricity Load Model
- [x] Initial data collection and feature engineering (advanced calendar + 20 spatial weather points)
- [x] Evaluate features for signal strength and establish model baselines
- [x] Experimental selection of the feature space
- [x] The sliding window chosen was the same as that used in Offor’s model (365/1).
- [x] Hyperparameter tuning and testing of custom weighting by day (half-life)
- [x] Model validation on a holdout set
- [x] Deploy to production

### Offshore Wind Model
- [x] Initial data collection and feature engineering (14 spatial weather points + calendar)
- [x] Evaluate features for signal strength and establish model baselines
- [x] Experimental selection of the feature space
- [x] Experimental selection of the sliding window configuration
- [x] ALTERNATIVE: Test the hypothesis that interpolating data points is superior to duplicating them with unique timestamps
- [x] Hyperparameter tuning and testing of custom loss functions
- [x] Model validation on a holdout set; finalize operational modes and hyperparameters
- [x] Deploy to production

### General
- [x] Set up repository structure
- [x] Implement data collection function from ENTSO-E
- [x] Implement data collection function for installed capacities
- [x] Implement functions to collect weather data using Open-Meteo Historical Forecast

### Web Interface
- [x] Create an MVP of a publicly accessible, daily-updated interface