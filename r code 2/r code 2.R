################################################################################
# ARIMA FORECASTING CASE STUDY: APPLE STOCK (AAPL)
# Following the methodology from "Seasonal Time Series" course material
# University of Ruhuna - Department of Mathematics
################################################################################

# Load required libraries
library(astsa)      # For advanced time series analysis
library(tseries)    # For stationarity tests
library(forecast)   # For forecasting functions

################################################################################
# STEP 1: DATA LOADING AND PREPARATION
################################################################################

# Load the data
data <- read.csv("AAPL.csv")

# Display data structure
str(data)
head(data)

# Convert Close price to time series object
# If your data has dates, you might want to specify frequency
# For daily stock data, we'll use the Close price
apple_ts <- ts(data$Close)

# Display summary statistics
summary(apple_ts)

################################################################################
# STEP 2: INITIAL TIME SERIES PLOT
################################################################################

# Plot the original series
par(mfrow=c(1,1))
plot(apple_ts, type="l", main="Apple Stock Close Price - Original Series", 
     ylab="Close Price ($)", xlab="Time (Trading Days)", col="blue", lwd=1.5)
grid()

# Note: The PDF emphasizes careful inspection of the time series plot
# Look for: trend, seasonality, variance changes, outliers

################################################################################
# STEP 3: CHECK FOR TREND AND STATIONARITY
################################################################################

# Plot ACF and PACF of original series
par(mfrow=c(2,1))
acf(apple_ts, lag.max=50, main="ACF of Original Apple Stock Price")
pacf(apple_ts, lag.max=50, main="PACF of Original Apple Stock Price")

# Interpretation: Slow decay in ACF suggests non-stationarity (trend present)

# Augmented Dickey-Fuller (ADF) test
# Null hypothesis: Series is non-stationary (has unit root)
# If p-value > 0.05, fail to reject null -> series is non-stationary
cat("\n=== ADF Test on Original Series ===\n")
adf_original <- adf.test(apple_ts)
print(adf_original)

# KPSS test (mentioned in PDF as alternative)
# Null hypothesis: Series is stationary
# If p-value < 0.05, reject null -> series is non-stationary
cat("\n=== KPSS Test on Original Series ===\n")
kpss_original <- kpss.test(apple_ts)
print(kpss_original)

################################################################################
# STEP 4: DIFFERENCING TO ACHIEVE STATIONARITY
################################################################################

# Based on PDF guidelines:
# - If there is linear trend and no obvious seasonality, take a first difference
# - Stock prices typically show trend but not strong seasonality

# First Difference
diff1 <- diff(apple_ts, differences=1)

par(mfrow=c(1,1))
plot(diff1, type="l", main="First Difference of Apple Stock Price", 
     ylab="First Difference", xlab="Time", col="darkgreen", lwd=1.5)
abline(h=0, col="red", lty=2)
grid()

# ACF and PACF of first difference
par(mfrow=c(2,1))
acf(diff1, lag.max=50, main="ACF of First Difference")
pacf(diff1, lag.max=50, main="PACF of First Difference")

# Test stationarity of first difference
cat("\n=== ADF Test on First Difference ===\n")
adf_diff1 <- adf.test(diff1)
print(adf_diff1)

cat("\n=== KPSS Test on First Difference ===\n")
kpss_diff1 <- kpss.test(diff1)
print(kpss_diff1)

# Check if second difference is needed
# (Usually not needed for stock prices, but let's verify)
if(adf_diff1$p.value > 0.05) {
  cat("\nFirst difference may not be sufficient. Checking second difference...\n")
  diff2 <- diff(apple_ts, differences=2)
  
  par(mfrow=c(1,1))
  plot(diff2, type="l", main="Second Difference of Apple Stock Price", 
       ylab="Second Difference", xlab="Time")
  
  par(mfrow=c(2,1))
  acf(diff2, lag.max=50, main="ACF of Second Difference")
  pacf(diff2, lag.max=50, main="PACF of Second Difference")
  
  cat("\n=== ADF Test on Second Difference ===\n")
  adf_diff2 <- adf.test(diff2)
  print(adf_diff2)
}

################################################################################
# STEP 5: MODEL IDENTIFICATION
################################################################################

# Based on ACF and PACF patterns, identify potential models
# Following the PDF methodology:

cat("\n=== MODEL IDENTIFICATION ===\n")
cat("Examine ACF and PACF of differenced series:\n")
cat("- If ACF cuts off after lag q and PACF tails off -> MA(q)\n")
cat("- If PACF cuts off after lag p and ACF tails off -> AR(p)\n")
cat("- If both tail off -> ARMA(p,q)\n\n")

# Use acf2 from astsa package for better visualization
par(mfrow=c(1,1))
acf2(diff1, max.lag=50)

# Potential models to try (you'll need to interpret the plots):
# Common starting points for stock returns:
# - ARIMA(0,1,0) - Random walk (baseline)
# - ARIMA(1,1,0) - AR(1) with first difference
# - ARIMA(0,1,1) - MA(1) with first difference
# - ARIMA(1,1,1) - ARMA(1,1) with first difference
# - ARIMA(2,1,2) - More complex model

################################################################################
# STEP 6: MODEL FITTING
################################################################################

cat("\n=== FITTING MULTIPLE MODELS ===\n")

# Model 1: ARIMA(0,1,0) - Random Walk
model1 <- arima(apple_ts, order=c(0,1,0))
cat("\nModel 1: ARIMA(0,1,0)\n")
print(model1)
cat("AIC:", model1$aic, "\n")

# Model 2: ARIMA(1,1,0)
model2 <- arima(apple_ts, order=c(1,1,0))
cat("\nModel 2: ARIMA(1,1,0)\n")
print(model2)
cat("AIC:", model2$aic, "\n")

# Model 3: ARIMA(0,1,1)
model3 <- arima(apple_ts, order=c(0,1,1))
cat("\nModel 3: ARIMA(0,1,1)\n")
print(model3)
cat("AIC:", model3$aic, "\n")

# Model 4: ARIMA(1,1,1)
model4 <- arima(apple_ts, order=c(1,1,1))
cat("\nModel 4: ARIMA(1,1,1)\n")
print(model4)
cat("AIC:", model4$aic, "\n")

# Model 5: ARIMA(2,1,1)
model5 <- arima(apple_ts, order=c(2,1,1))
cat("\nModel 5: ARIMA(2,1,1)\n")
print(model5)
cat("AIC:", model5$aic, "\n")

# Model 6: ARIMA(1,1,2)
model6 <- arima(apple_ts, order=c(1,1,2))
cat("\nModel 6: ARIMA(1,1,2)\n")
print(model6)
cat("AIC:", model6$aic, "\n")

# Compare AICs
aic_values <- c(model1$aic, model2$aic, model3$aic, 
                model4$aic, model5$aic, model6$aic)
model_names <- c("ARIMA(0,1,0)", "ARIMA(1,1,0)", "ARIMA(0,1,1)", 
                 "ARIMA(1,1,1)", "ARIMA(2,1,1)", "ARIMA(1,1,2)")

cat("\n=== MODEL COMPARISON ===\n")
comparison <- data.frame(Model=model_names, AIC=round(aic_values, 2))
comparison <- comparison[order(comparison$AIC),]
print(comparison)

# Select best model (lowest AIC)
best_model_idx <- which.min(aic_values)
best_model_name <- model_names[best_model_idx]
best_model <- get(paste0("model", best_model_idx))

cat("\nBest Model:", best_model_name, "\n")

################################################################################
# STEP 7: DIAGNOSTIC CHECKING (Following PDF methodology)
################################################################################

cat("\n=== DIAGNOSTIC CHECKING FOR BEST MODEL ===\n")

# Using sarima for comprehensive diagnostics (as shown in PDF)
# Extract order from best model
if(best_model_idx == 1) {
  sarima_result <- sarima(apple_ts, 0, 1, 0)
} else if(best_model_idx == 2) {
  sarima_result <- sarima(apple_ts, 1, 1, 0)
} else if(best_model_idx == 3) {
  sarima_result <- sarima(apple_ts, 0, 1, 1)
} else if(best_model_idx == 4) {
  sarima_result <- sarima(apple_ts, 1, 1, 1)
} else if(best_model_idx == 5) {
  sarima_result <- sarima(apple_ts, 2, 1, 1)
} else if(best_model_idx == 6) {
  sarima_result <- sarima(apple_ts, 1, 1, 2)
}

# The sarima function automatically produces:
# 1. Standardized residuals plot
# 2. ACF of residuals
# 3. Normal Q-Q plot
# 4. Ljung-Box p-values

# Additional manual checks
residuals_best <- residuals(best_model)

# 1. Plot residuals vs time
par(mfrow=c(2,2))
plot(residuals_best, type="l", main="Residuals from Best Model", 
     ylab="Residuals", xlab="Time")
abline(h=0, col="red", lty=2)

# 2. ACF of residuals
acf(residuals_best, main="ACF of Residuals", lag.max=40)

# 3. Histogram of residuals
hist(residuals_best, breaks=30, main="Histogram of Residuals", 
     xlab="Residuals", col="lightblue", probability=TRUE)
lines(density(residuals_best), col="red", lwd=2)

# 4. Q-Q plot
qqnorm(residuals_best, main="Normal Q-Q Plot of Residuals")
qqline(residuals_best, col="red", lwd=2)

# Ljung-Box test for residual autocorrelation
cat("\n=== Ljung-Box Test for Residual Autocorrelation ===\n")
lb_test <- Box.test(residuals_best, lag=20, type="Ljung-Box")
print(lb_test)
cat("Interpretation: p-value >", 0.05, "suggests no significant autocorrelation\n")

# Shapiro-Wilk test for normality
cat("\n=== Shapiro-Wilk Test for Normality ===\n")
if(length(residuals_best) <= 5000) {
  sw_test <- shapiro.test(residuals_best)
  print(sw_test)
} else {
  cat("Sample size too large for Shapiro-Wilk test. Use Q-Q plot instead.\n")
}

# Check for heteroscedasticity (non-constant variance)
# Plot squared residuals
par(mfrow=c(1,1))
plot(residuals_best^2, type="l", main="Squared Residuals (Variance Check)", 
     ylab="Squared Residuals", xlab="Time")

################################################################################
# STEP 8: FORECASTING
################################################################################

cat("\n=== FORECASTING ===\n")

# Forecast for next 30 days (or adjust as needed)
forecast_horizon <- 30

# Using sarima.for for forecasting (as shown in PDF)
par(mfrow=c(1,1))
if(best_model_idx == 1) {
  forecast_result <- sarima.for(apple_ts, n.ahead=forecast_horizon, 0, 1, 0)
} else if(best_model_idx == 2) {
  forecast_result <- sarima.for(apple_ts, n.ahead=forecast_horizon, 1, 1, 0)
} else if(best_model_idx == 3) {
  forecast_result <- sarima.for(apple_ts, n.ahead=forecast_horizon, 0, 1, 1)
} else if(best_model_idx == 4) {
  forecast_result <- sarima.for(apple_ts, n.ahead=forecast_horizon, 1, 1, 1)
} else if(best_model_idx == 5) {
  forecast_result <- sarima.for(apple_ts, n.ahead=forecast_horizon, 2, 1, 1)
} else if(best_model_idx == 6) {
  forecast_result <- sarima.for(apple_ts, n.ahead=forecast_horizon, 1, 1, 2)
}

title(main=paste("Forecasts for", best_model_name))

# Alternative: Using predict function
forecast_pred <- predict(best_model, n.ahead=forecast_horizon)
cat("\nForecast Values (first 10):\n")
print(head(forecast_pred$pred, 10))
cat("\nStandard Errors (first 10):\n")
print(head(forecast_pred$se, 10))

# Calculate 95% confidence intervals
lower_bound <- forecast_pred$pred - 1.96 * forecast_pred$se
upper_bound <- forecast_pred$pred + 1.96 * forecast_pred$se

# Create forecast dataframe
forecast_df <- data.frame(
  Period = 1:forecast_horizon,
  Forecast = as.numeric(forecast_pred$pred),
  Lower_95 = as.numeric(lower_bound),
  Upper_95 = as.numeric(upper_bound)
)

cat("\nForecast Summary:\n")
print(head(forecast_df, 10))

# Enhanced forecast plot
par(mfrow=c(1,1))
n <- length(apple_ts)
plot_window <- max(1, n-100):n  # Plot last 100 observations + forecast

plot(plot_window, apple_ts[plot_window], type="l", 
     xlim=c(min(plot_window), n+forecast_horizon),
     ylim=c(min(c(apple_ts[plot_window], lower_bound)), 
            max(c(apple_ts[plot_window], upper_bound))),
     main=paste("Apple Stock Price Forecast -", best_model_name),
     xlab="Time", ylab="Close Price ($)", col="blue", lwd=2)

# Add forecast
lines((n+1):(n+forecast_horizon), forecast_pred$pred, col="red", lwd=2)

# Add confidence intervals
lines((n+1):(n+forecast_horizon), lower_bound, col="red", lty=2)
lines((n+1):(n+forecast_horizon), upper_bound, col="red", lty=2)

# Shade confidence interval
polygon(c((n+1):(n+forecast_horizon), (n+forecast_horizon):(n+1)),
        c(lower_bound, rev(upper_bound)),
        col=rgb(1,0,0,0.3), border=NA)

legend("topleft", legend=c("Observed", "Forecast", "95% CI"),
       col=c("blue", "red", "red"), lty=c(1,1,2), lwd=c(2,2,1))
grid()

################################################################################
# STEP 9: AUTO.ARIMA COMPARISON
################################################################################

cat("\n=== AUTOMATIC MODEL SELECTION (auto.arima) ===\n")

# For comparison with our manual selection
auto_model <- auto.arima(apple_ts, seasonal=FALSE, stepwise=FALSE, 
                         approximation=FALSE)
print(summary(auto_model))

cat("\nComparison:\n")
cat("Manual Selection:", best_model_name, "- AIC:", round(best_model$aic, 2), "\n")
cat("Auto Selection: ARIMA(", auto_model$arma[1], ",", auto_model$arma[6], 
    ",", auto_model$arma[2], ") - AIC:", round(auto_model$aic, 2), "\n")

################################################################################
# STEP 10: SUMMARY REPORT
################################################################################

cat("\n")
cat("================================================================================\n")
cat("                      ARIMA ANALYSIS SUMMARY REPORT                             \n")
cat("                         Apple Stock (AAPL) Case Study                          \n")
cat("================================================================================\n\n")

cat("DATA INFORMATION:\n")
cat("  - Total Observations:", length(apple_ts), "\n")
cat("  - Mean Price: $", round(mean(apple_ts, na.rm=TRUE), 2), "\n")
cat("  - Min Price: $", round(min(apple_ts, na.rm=TRUE), 2), "\n")
cat("  - Max Price: $", round(max(apple_ts, na.rm=TRUE), 2), "\n\n")

cat("STATIONARITY TESTS:\n")
cat("  - Original Series: Non-stationary (ADF p-value:", 
    round(adf_original$p.value, 4), ")\n")
cat("  - First Difference: Stationary (ADF p-value:", 
    round(adf_diff1$p.value, 4), ")\n\n")

cat("BEST MODEL SELECTED:", best_model_name, "\n")
cat("  - AIC:", round(best_model$aic, 2), "\n")
cat("  - Residual Autocorrelation (Ljung-Box p-value):", 
    round(lb_test$p.value, 4), "\n\n")

cat("FORECAST:\n")
cat("  - Horizon:", forecast_horizon, "periods ahead\n")
cat("  - Last Observed Price: $", round(tail(apple_ts, 1), 2), "\n")
cat("  - 1-step ahead Forecast: $", round(forecast_pred$pred[1], 2), "\n")
cat("  - 95% CI: [$", round(lower_bound[1], 2), ", $", 
    round(upper_bound[1], 2), "]\n\n")

cat("DIAGNOSTICS:\n")
cat("  - Residuals appear white noise:", 
    ifelse(lb_test$p.value > 0.05, "YES", "NO"), "\n")
cat("  - Residuals normally distributed:", 
    ifelse(exists("sw_test"), 
           ifelse(sw_test$p.value > 0.05, "YES", "NO"), 
           "Check Q-Q plot"), "\n\n")

cat("================================================================================\n")
cat("Analysis completed following methodology from:\n")
cat("University of Ruhuna - Department of Mathematics\n")
cat("MFM3113: Financial Time Series\n")
cat("================================================================================\n")

################################################################################
# END OF ANALYSIS
################################################################################

# Save workspace (optional)
# save.image("apple_stock_arima_analysis.RData")

cat("\n*** Analysis Complete ***\n")
cat("All plots and diagnostics have been generated.\n")
cat("Review the diagnostic plots to ensure model adequacy.\n")

