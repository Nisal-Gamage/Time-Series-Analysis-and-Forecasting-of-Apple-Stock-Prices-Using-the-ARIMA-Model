# Time-Series-Analysis-and-Forecasting-of-Apple-Stock-Prices-Using-the-ARIMA-Model


# ARIMA FORECASTING CASE STUDY: APPLE STOCK (AAPL)
# WITH SEASONAL DIFFERENCING ANALYSIS
# Following the methodology from "Seasonal Time Series" course material
# University of Ruhuna - Department of Mathematics
################################################################################

# Load required libraries
library(astsa)      # For advanced time series analysis
library(tseries)    # For stationarity tests
library(forecast)   # For forecasting functions
library(dplyr)
library(gridExtra)
library(TSA)
################################################################################
# STEP 1: DATA LOADING AND PREPARATION
################################################################################

# Load the data
data <- read.csv("AAPL.csv")

# Display data structure
str(data)
head(data)
cat("\nTotal observations:", nrow(data), "\n")

# Convert Close price to time series object
# For stock data, we'll specify frequency based on your data pattern
# If daily data over years: frequency could be 252 (trading days/year)
# If weekly data: frequency = 52
# If monthly data: frequency = 12

# Let's first check the data to determine appropriate frequency
cat("\nChecking data structure to determine seasonality...\n")

# Assuming daily data - set frequency to 252 (trading days per year)
# Adjust this based on your actual data frequency

apple_ts <- ts(data$Close, frequency=52)

# Alternative: If you have weekly data, use frequency=52
# apple_ts <- ts(data$Close, frequency=52)

# Alternative: If you have monthly data, use frequency=12
# apple_ts <- ts(data$Close, frequency=12)

# Display summary statistics
summary(apple_ts)
cat("\nMean:", mean(apple_ts), "\n")
cat("Std Dev:", sd(apple_ts), "\n")
acat("Min:", min(apple_ts), "\n")
cat("Max:", max(apple_ts), "\n")

################################################################################
# STEP 2: INITIAL TIME SERIES PLOT AND SEASONALITY EXPLORATION
################################################################################

# Plot the original series
par(mfrow=c(1,1))
plot(apple_ts, type="l", main="Apple Stock Close Price - Original Series", 
     ylab="Close Price ($)", xlab="Time", col="blue", lwd=1.5)
grid()

# Check for seasonality using decomposition
# This helps visualize trend and seasonal components
cat("\n=== TIME SERIES DECOMPOSITION ===\n")
decomp <- decompose(apple_ts)

par(mfrow=c(4,1))
plot(decomp$x, main="Original Series", ylab="Price", col="blue")
plot(decomp$trend, main="Trend Component", ylab="Trend", col="darkgreen")
plot(decomp$seasonal, main="Seasonal Component", ylab="Seasonal", col="red")
plot(decomp$random, main="Random Component", ylab="Random", col="purple")

# Monthly/Seasonal means plot (following PDF methodology)
# This is crucial for detecting seasonality as shown in Colorado River example
cat("\n=== SEASONAL PATTERN ANALYSIS ===\n")
ss
# For different frequencies, adjust accordingly:
S <- frequency(apple_ts)  # Get the seasonal period

if(S >= 12) {
  # Create matrix to examine seasonal patterns
  # Number of complete cycles
  n_complete <- floor(length(apple_ts) / S)
  
  if(n_complete > 0) {
    # Truncate to complete cycles
    ts_complete <- apple_ts[1:(n_complete * S)]
    
    # Create matrix with each row as one cycle
    seasonal_matrix <- matrix(ts_complete, ncol=S, byrow=TRUE)
    
    # Calculate means for each seasonal period
    seasonal_means <- apply(seasonal_matrix, 2, mean, na.rm=TRUE)
    
    par(mfrow=c(1,1))
    plot(1:S, seasonal_means, type="b", 
         main=paste("Seasonal Means Plot (Period =", S, ")"),
         xlab=paste("Period within Season (1 to", S, ")"), 
         ylab="Mean Price ($)",
         col="blue", lwd=2, pch=19)
    grid()
    
    # Check variance of seasonal means
    seasonal_var <- var(seasonal_means)
    overall_var <- var(apple_ts, na.rm=TRUE)
    
    cat("Seasonal means variance:", seasonal_var, "\n")
    cat("Overall variance:", overall_var, "\n")
    cat("Ratio:", seasonal_var/overall_var, "\n")
    
    if(seasonal_var/overall_var > 0.01) {
      cat("** Seasonality may be present **\n")
    } else {
      cat("** Weak or no seasonality detected **\n")
    }
  }
}

################################################################################
# STEP 3: ACF/PACF OF ORIGINAL SERIES - CHECK FOR STATIONARITY
################################################################################

# Plot ACF and PACF of original series

acf(apple_ts, lag.max=3*S, main="ACF of Original Apple Stock Price")
pacf(apple_ts, lag.max=3*S, main="PACF of Original Apple Stock Price")

# Look for seasonality in ACF at multiples of S
cat("\n=== ACF VALUES AT SEASONAL LAGS ===\n")
acf_vals <- acf(apple_ts, lag.max=3*S, plot=FALSE)
seasonal_lags <- c(S, 2*S, 3*S)
cat("ACF at seasonal lags:\n")
for(lag in seasonal_lags) {
  if(lag <= length(acf_vals$acf)) {
    cat("Lag", lag, ":", round(acf_vals$acf[lag+1], 4), "\n")
  }
}
cat("\n=== ACF VALUES AT SEASONAL LAGS ===\n")
pacf_vals <- pacf(apple_ts, lag.max=3*S, plot=FALSE)
seasonal_lags <- c(S, 2*S, 3*S)
cat("ACF at seasonal lags:\n")
for(lag in seasonal_lags) {
  if(lag <= length(pacf_vals$pacf)) {
    cat("Lag", lag, ":", round(pacf_vals$pacf[lag+1], 4), "\n")
  }
}

# Interpretation: Slow decay in ACF suggests non-stationarity (trend present)
# Significant spikes at seasonal lags suggest seasonality

# Augmented Dickey-Fuller (ADF) test
cat("\n=== ADF Test on Original Series ===\n")
adf_original <- adf.test(apple_ts)
print(adf_original)

# KPSS test
cat("\n=== KPSS Test on Original Series ===\n")
kpss_original <- kpss.test(apple_ts)
print(kpss_original)

################################################################################
# STEP 4: REGULAR (NON-SEASONAL) DIFFERENCING
################################################################################

cat("\n=== APPLYING FIRST DIFFERENCE (d=1) ===\n")

# First Difference (removes trend)
diff1 <- diff(apple_ts, differences=1)

par(mfrow=c(1,1))
plot(diff1, type="l", main="First Difference of Apple Stock Price", 
     ylab="First Difference", xlab="Time", col="darkgreen", lwd=1.5)
abline(h=0, col="red", lty=2)
grid()

# ACF and PACF of first difference
par(mfrow=c(2,1))
acf(diff1, lag.max=3*S, main="ACF of First Difference")
pacf(diff1, lag.max=3*S, main="PACF of First Difference")

# Check for remaining seasonality after first difference
cat("\n=== ACF AT SEASONAL LAGS (After First Diff) ===\n")
acf_diff1 <- acf(diff1, lag.max=3*S, plot=FALSE)
for(lag in seasonal_lags) {
  if(lag <= length(acf_diff1$acf)) {
    cat("Lag", lag, ":", round(acf_diff1$acf[lag+1], 4), "\n")
  }
}

# Test stationarity of first difference
cat("\n=== ADF Test on First Difference ===\n")
adf_diff1 <- adf.test(diff1)
print(adf_diff1)

################################################################################
# STEP 5: SEASONAL DIFFERENCING (Following PDF Guidelines)
################################################################################

cat("\n=== APPLYING SEASONAL DIFFERENCING ===\n")
cat("Seasonal Period (S) =", S, "\n\n")

# Seasonal differencing: (1 - B^S)x_t = x_t - x_{t-S}
diff_seasonal <- diff(apple_ts, lag=S)

par(mfrow=c(1,1))
plot(diff_seasonal, type="l", 
     main=paste("Seasonal Difference of Apple Stock (lag =", S, ")"),
     ylab="Seasonal Difference", xlab="Time", col="darkgreen", lwd=1.5)
abline(h=0, col="red", lty=2)
grid()

# ACF and PACF of seasonal difference
par(mfrow=c(2,1))
acf(diff_seasonal, lag.max=3*S, main="ACF of Seasonal Difference")
pacf(diff_seasonal, lag.max=3*S, main="PACF of Seasonal Difference")

# Interpretation guide (from PDF):
# - Non-seasonal behavior: Look at first few lags (1, 2, 3...)
# - Seasonal behavior: Look at multiples of S (S, 2S, 3S...)

cat("\n=== INTERPRETATION OF SEASONAL DIFFERENCING ===\n")
cat("Non-seasonal patterns: Examine lags 1-5\n")
cat("Seasonal patterns: Examine lags", S, ",", 2*S, ",", 3*S, "\n\n")

# Test stationarity after seasonal differencing
cat("=== ADF Test on Seasonal Difference ===\n")
adf_diff_seasonal <- adf.test(diff_seasonal)
print(adf_diff_seasonal)


################################################################################
# STEP 6: COMBINED DIFFERENCING (Both Trend and Seasonal)
################################################################################

cat("\n=== APPLYING BOTH FIRST AND SEASONAL DIFFERENCING ===\n")
cat("Following PDF: (1 - B^S)(1 - B)x_t\n\n")

# First take seasonal difference, then first difference
# This is equivalent to: (1 - B)(1 - B^S)x_t
diff_both_v1 <- diff(diff_seasonal, differences=1)

# Or: First take first difference, then seasonal difference
# This gives the same result due to commutativity
diff_both_v2 <- diff(diff1, lag=S)

# Verify they're the same (aside from NA positions)
cat("Both approaches give same result:", 
    all.equal(as.numeric(na.omit(diff_both_v1)), 
              as.numeric(na.omit(diff_both_v2))), "\n\n")

# Use the first approach
diff_both <- diff_both_v1

par(mfrow=c(1,1))
plot(diff_both, type="l", 
     main="First and Seasonal Differences Combined",
     ylab="Differenced Series", xlab="Time", col="darkred", lwd=1.5)
abline(h=0, col="blue", lty=2)
grid()

# ACF and PACF of combined differences
par(mfrow=c(2,1))
acf(diff_both, lag.max=3*S, main="ACF of First + Seasonal Differences")
pacf(diff_both, lag.max=3*S, main="PACF of First + Seasonal Differences")

# Better visualization with acf2
par(mfrow=c(1,1))
acf2(diff_both, max.lag=3*S)


cat("\n=== ADF Test on Combined Differences ===\n")
adf_diff_both <- adf.test(diff_both)
print(adf_diff_both)

################################################################################
# STEP 7: COMPARISON OF DIFFERENCING APPROACHES
################################################################################

cat("\n=== SUMMARY OF DIFFERENCING APPROACHES ===\n\n")

comparison_df <- data.frame(
  Approach = c("Original", "First Diff (d=1)", 
               paste("Seasonal Diff (D=1, S=", S, ")", sep=""),
               "Both (d=1, D=1)"),
  ADF_pvalue = c(adf_original$p.value, 
                 adf_diff1$p.value,
                 adf_diff_seasonal$p.value,
                 adf_diff_both$p.value),
  Stationary = c(adf_original$p.value < 0.05,
                 adf_diff1$p.value < 0.05,
                 adf_diff_seasonal$p.value < 0.05,
                 adf_diff_both$p.value < 0.05),
  Variance = c(var(apple_ts, na.rm=TRUE),
               var(diff1, na.rm=TRUE),
               var(diff_seasonal, na.rm=TRUE),
               var(diff_both, na.rm=TRUE))
)

print(comparison_df)

cat("\n** RECOMMENDATION **\n")
if(comparison_df$Stationary[2] && comparison_df$Variance[2] < comparison_df$Variance[4]) {
  cat("First difference (d=1) appears sufficient\n")
  cat("Seasonal differencing may not be necessary\n")
  selected_diff <- "first"
  working_series <- diff1
  d_order <- 1
  D_order <- 0
} else if(comparison_df$Stationary[3]) {
  cat("Seasonal differencing (D=1) may be useful\n")
  selected_diff <- "seasonal"
  working_series <- diff_seasonal
  d_order <- 0
  D_order <- 1
} else {
  cat("Combined differencing (d=1, D=1) recommended\n")
  selected_diff <- "both"
  working_series <- diff_both
  d_order <- 1
  D_order <- 1
}

################################################################################
# STEP 8: MODEL IDENTIFICATION FOR SEASONAL ARIMA
################################################################################

cat("\n=== MODEL IDENTIFICATION ===\n")
cat("Working with:", selected_diff, "difference(s)\n\n")

# Examine ACF and PACF more carefully
par(mfrow=c(1,1))
acf2(working_series, max.lag=min(3*S, 60))

cat("\n** IDENTIFICATION GUIDELINES (from PDF) **\n")
cat("Non-seasonal component (look at lags 1-5):\n")
cat("  - If ACF cuts off and PACF tails off → MA(q)\n")
cat("  - If PACF cuts off and ACF tails off → AR(p)\n")
cat("  - If both tail off → ARMA(p,q)\n\n")


cat("Seasonal component (look at lags", S, ",", 2*S, ",", 3*S, "):\n")
cat("  - If ACF cuts off at seasonal lags → Seasonal MA(Q)\n")
cat("  - If PACF cuts off at seasonal lags → Seasonal AR(P)\n")
cat("  - If both tail off → Seasonal ARMA(P,Q)\n\n")

# Get ACF/PACF values for interpretation
acf_work <- acf(working_series, lag.max=3*S, plot=FALSE)
pacf_work <- pacf(working_series, lag.max=3*S, plot=FALSE)

# Non-seasonal lags
cat("Non-seasonal behavior (lags 1-5):\n")
cat("ACF: ", round(acf_work$acf[2:6], 3), "\n")
cat("PACF:", round(pacf_work$acf[1:5], 3), "\n\n")

# Seasonal lags
cat("Seasonal behavior:\n")
if(S <= length(acf_work$acf)) {
  cat("Lag", S, "- ACF:", round(acf_work$acf[S+1], 3), 
      "PACF:", round(pacf_work$acf[S], 3), "\n")
}
if(2*S <= length(acf_work$acf)) {
  cat("Lag", 2*S, "- ACF:", round(acf_work$acf[2*S+1], 3), 
      "PACF:", round(pacf_work$acf[2*S], 3), "\n")
}

################################################################################
# STEP 9: FIT MULTIPLE SEASONAL ARIMA MODELS
################################################################################

cat("\n=== FITTING SEASONAL ARIMA MODELS ===\n")
cat("Format: ARIMA(p,d,q) × (P,D,Q)_S\n")
cat("where S =", S, "\n\n")

# We'll fit various models based on the identification
# Models to try:

models_list <- list()
model_names <- c()
aic_values <- c()

# Model 1: ARIMA(0,1,0) × (0,0,0) - Random Walk (baseline)
cat("Fitting Model 1: ARIMA(0,1,0) × (0,0,0)_", S, "\n", sep="")
m1 <- tryCatch({
  arima(apple_ts, order=c(0,1,0), seasonal=list(order=c(0,0,0), period=S))
}, error=function(e) NULL)
if(!is.null(m1)) {
  models_list[[1]] <- m1
  model_names <- c(model_names, "ARIMA(0,1,0)×(0,0,0)")
  aic_values <- c(aic_values, m1$aic)
  cat("AIC:", m1$aic, "\n\n")
}

# Model 2: ARIMA(1,1,0) × (0,0,0) - AR(1) with first diff
cat("Fitting Model 2: ARIMA(1,1,0) × (0,0,0)_", S, "\n", sep="")
m2 <- tryCatch({
  arima(apple_ts, order=c(1,1,0), seasonal=list(order=c(0,0,0), period=S))
}, error=function(e) NULL)
if(!is.null(m2)) {
  models_list[[2]] <- m2
  model_names <- c(model_names, "ARIMA(1,1,0)×(0,0,0)")
  aic_values <- c(aic_values, m2$aic)
  cat("AIC:", m2$aic, "\n\n")
}

# Model 3: ARIMA(0,1,1) × (0,0,0) - MA(1) with first diff
cat("Fitting Model 3: ARIMA(0,1,1) × (0,0,0)_", S, "\n", sep="")
m3 <- tryCatch({
  arima(apple_ts, order=c(0,1,1), seasonal=list(order=c(0,0,0), period=S))
}, error=function(e) NULL)
if(!is.null(m3)) {
  models_list[[3]] <- m3
  model_names <- c(model_names, "ARIMA(0,1,1)×(0,0,0)")
  aic_values <- c(aic_values, m3$aic)
  cat("AIC:", m3$aic, "\n\n")
}

# Model 4: ARIMA(1,1,1) × (0,0,0)
cat("Fitting Model 4: ARIMA(1,1,1) × (0,0,0)_", S, "\n", sep="")
m4 <- tryCatch({
  arima(apple_ts, order=c(1,1,1), seasonal=list(order=c(0,0,0), period=S))
}, error=function(e) NULL)
if(!is.null(m4)) {
  models_list[[4]] <- m4
  model_names <- c(model_names, "ARIMA(1,1,1)×(0,0,0)")
  aic_values <- c(aic_values, m4$aic)
  cat("AIC:", m4$aic, "\n\n")
}

# Model 5: ARIMA(0,1,0) × (1,0,0)_S - Seasonal AR(1)
cat("Fitting Model 5: ARIMA(0,1,0) × (1,0,0)_", S, "\n", sep="")
m5 <- tryCatch({
  arima(apple_ts, order=c(0,1,0), seasonal=list(order=c(1,0,0), period=S))
}, error=function(e) NULL)
if(!is.null(m5)) {
  models_list[[5]] <- m5
  model_names <- c(model_names, paste0("ARIMA(0,1,0)×(1,0,0)_", S))
  aic_values <- c(aic_values, m5$aic)
  cat("AIC:", m5$aic, "\n\n")
}

# Model 6: ARIMA(0,1,0) × (0,1,0)_S - Seasonal differencing
cat("Fitting Model 6: ARIMA(0,1,0) × (0,1,0)_", S, "\n", sep="")
m6 <- tryCatch({
  arima(apple_ts, order=c(0,1,0), seasonal=list(order=c(0,1,0), period=S))
}, error=function(e) NULL)
if(!is.null(m6)) {
  models_list[[6]] <- m6
  model_names <- c(model_names, paste0("ARIMA(0,1,0)×(0,1,0)_", S))
  aic_values <- c(aic_values, m6$aic)
  cat("AIC:", m6$aic, "\n\n")
}

# Model 7: ARIMA(0,1,0) × (0,0,1)_S - Seasonal MA(1)
cat("Fitting Model 7: ARIMA(0,1,0) × (0,0,1)_", S, "\n", sep="")
m7 <- tryCatch({
  arima(apple_ts, order=c(0,1,0), seasonal=list(order=c(0,0,1), period=S))
}, error=function(e) NULL)
if(!is.null(m7)) {
  models_list[[7]] <- m7
  model_names <- c(model_names, paste0("ARIMA(0,1,0)×(0,0,1)_", S))
  aic_values <- c(aic_values, m7$aic)
  cat("AIC:", m7$aic, "\n\n")
}

# Model 8: ARIMA(1,1,0) × (0,1,0)_S - Following PDF Colorado River example
cat("Fitting Model 8: ARIMA(1,1,0) × (0,1,0)_", S, "\n", sep="")
m8 <- tryCatch({
  arima(apple_ts, order=c(1,1,0), seasonal=list(order=c(0,1,0), period=S))
}, error=function(e) NULL)
if(!is.null(m8)) {
  models_list[[8]] <- m8
  model_names <- c(model_names, paste0("ARIMA(1,1,0)×(0,1,0)_", S))
  aic_values <- c(aic_values, m8$aic)
  cat("AIC:", m8$aic, "\n\n")
}

# Model 9: ARIMA(1,1,0) × (0,0,1)_S - Following PDF Colorado River model
cat("Fitting Model 9: ARIMA(1,1,0) × (0,0,1)_", S, "\n", sep="")
m9 <- tryCatch({
  arima(apple_ts, order=c(1,1,0), seasonal=list(order=c(0,0,1), period=S))
}, error=function(e) NULL)
if(!is.null(m9)) {
  models_list[[9]] <- m9
  model_names <- c(model_names, paste0("ARIMA(1,1,0)×(0,0,1)_", S))
  aic_values <- c(aic_values, m9$aic)
  cat("AIC:", m9$aic, "\n\n")
}

# Model 10: ARIMA(0,1,1) × (0,1,1)_S - Following PDF CO2 "airline model"
cat("Fitting Model 10: ARIMA(0,1,1) × (0,1,1)_", S, "\n", sep="")
m10 <- tryCatch({
  arima(apple_ts, order=c(0,1,1), seasonal=list(order=c(0,1,1), period=S))
}, error=function(e) NULL)
if(!is.null(m10)) {
  models_list[[10]] <- m10
  model_names <- c(model_names, paste0("ARIMA(0,1,1)×(0,1,1)_", S))
  aic_values <- c(aic_values, m10$aic)
  cat("AIC:", m10$aic, "\n\n")
}

# Model 11: ARIMA(1,1,1) × (0,0,1)_S
cat("Fitting Model 11: ARIMA(1,1,1) × (0,0,1)_", S, "\n", sep="")
m11 <- tryCatch({
  arima(apple_ts, order=c(1,1,1), seasonal=list(order=c(0,0,1), period=S))
}, error=function(e) NULL)
if(!is.null(m11)) {
  models_list[[11]] <- m11
  model_names <- c(model_names, paste0("ARIMA(1,1,1)×(0,0,1)_", S))
  aic_values <- c(aic_values, m11$aic)
  cat("AIC:", m11$aic, "\n\n")
}

# Model 12: ARIMA(1,1,1) × (1,0,0)_S
cat("Fitting Model 12: ARIMA(1,1,1) × (1,0,0)_", S, "\n", sep="")
m12 <- tryCatch({
  arima(apple_ts, order=c(1,1,1), seasonal=list(order=c(1,0,0), period=S))
}, error=function(e) NULL)
if(!is.null(m12)) {
  models_list[[12]] <- m12
  model_names <- c(model_names, paste0("ARIMA(1,1,1)×(1,0,0)_", S))
  aic_values <- c(aic_values, m12$aic)
  cat("AIC:", m12$aic, "\n\n")
}

# Compare all models
cat("=== MODEL COMPARISON ===\n")
comparison <- data.frame(
  Model = model_names,
  AIC = round(aic_values, 2)
)
comparison <- comparison[order(comparison$AIC),]
rownames(comparison) <- NULL
print(comparison)

# Select best model
best_idx <- which.min(aic_values)
best_model <- models_list[[best_idx]]
best_model_name <- model_names[best_idx]

cat("\n** BEST MODEL:", best_model_name, "**\n")
cat("AIC:", round(best_model$aic, 2), "\n\n")
print(best_model)

################################################################################
# STEP 10: DIAGNOSTIC CHECKING USING SARIMA (Following PDF)
################################################################################

cat("\n=== COMPREHENSIVE DIAGNOSTICS (using sarima) ===\n")

# Extract orders from best model
# Parse the model name to get orders
# This is a bit tricky, so we'll manually check which model won

# For demonstration, let's run diagnostics on a few top models
cat("\nDiagnostics for BEST model:", best_model_name, "\n")

# We need to extract p,d,q,P,D,Q from the best model
# Since we fitted them explicitly, we can check which one it is

# Run sarima diagnostic for the best model
if(best_idx == 1) sarima_result <- sarima(apple_ts, 0,1,0,0,0,0,S)
if(best_idx == 2) sarima_result <- sarima(apple_ts, 1,1,0,0,0,0,S)
if(best_idx == 3) sarima_result <- sarima(apple_ts, 0,1,1,0,0,0,S)
if(best_idx == 4) sarima_result <- sarima(apple_ts, 1,1,1,0,0,0,S)
if(best_idx == 5) sarima_result <- sarima(apple_ts, 0,1,0,1,0,0,S)
if(best_idx == 6) sarima_result <- sarima(apple_ts, 0,1,0,0,1,0,S)
if(best_idx == 7) sarima_result <- sarima(apple_ts, 0,1,0,0,0,1,S)
if(best_idx == 8) sarima_result <- sarima(apple_ts, 1,1,0,0,1,0,S)
if(best_idx == 9) sarima_result <- sarima(apple_ts, 1,1,0,0,0,1,S)
if(best_idx == 10) sarima_result <- sarima(apple_ts, 0,1,1,0,1,1,S)
if(best_idx == 11) sarima_result <- sarima(apple_ts, 1,1,1,0,0,1,S)
if(best_idx == 12) sarima_result <- sarima(apple_ts, 1,1,1,1,0,0,S)

# Manual residual analysis
residuals_best <- residuals(best_model)

# Ljung-Box test
cat("\n=== Ljung-Box Test ===\n")
lb_test <- Box.test(residuals_best, lag=min(20, S), type="Ljung-Box")
print(lb_test)
cat("\nInterpretation: p-value >", 0.05, "suggests residuals are white noise\n")









################################################################################
# STEP 11: FORECASTING WITH SEASONAL MODEL
################################################################################

cat("\n=== FORECASTING WITH SEASONAL ARIMA ===\n")

# Forecast horizon
forecast_horizon <- 52 # Adjust as needed

# Use sarima.for for forecasting (as in PDF examples)
par(mfrow=c(1,1))

cat("Generating forecasts for", forecast_horizon, "periods ahead...\n")

# Generate forecast based on best model
if(best_idx == 1) forecast_result <- sarima.for(apple_ts, n.ahead=forecast_horizon, 0,1,0,0,0,0,S)
if(best_idx == 2) forecast_result <- sarima.for(apple_ts, n.ahead=forecast_horizon, 1,1,0,0,0,0,S)
if(best_idx == 3) forecast_result <- sarima.for(apple_ts, n.ahead=forecast_horizon, 0,1,1,0,0,0,S)
if(best_idx == 4) forecast_result <- sarima.for(apple_ts, n.ahead=forecast_horizon, 1,1,1,0,0,0,S)
if(best_idx == 5) forecast_result <- sarima.for(apple_ts, n.ahead=forecast_horizon, 0,1,0,1,0,0,S)
if(best_idx == 6) forecast_result <- sarima.for(apple_ts, n.ahead=forecast_horizon, 0,1,0,0,1,0,S)
if(best_idx == 7) forecast_result <- sarima.for(apple_ts, n.ahead=forecast_horizon, 0,1,0,0,0,1,S)
if(best_idx == 8) forecast_result <- sarima.for(apple_ts, n.ahead=forecast_horizon, 1,1,0,0,1,0,S)
if(best_idx == 9) forecast_result <- sarima.for(apple_ts, n.ahead=forecast_horizon, 1,1,0,0,0,1,S)
if(best_idx == 10) forecast_result <- sarima.for(apple_ts, n.ahead=forecast_horizon, 0,1,1,0,1,1,S)
if(best_idx == 11) forecast_result <- sarima.for(apple_ts, n.ahead=forecast_horizon, 1,1,1,0,0,1,S)
if(best_idx == 12) forecast_result <- sarima.for(apple_ts, n.ahead=forecast_horizon, 1,1,1,1,0,0,S)

title(main=paste("Forecast:", best_model_name))

# Alternative using predict
forecast_pred <- predict(best_model, n.ahead=forecast_horizon)

# Calculate confidence intervals
lower_95 <- forecast_pred$pred - 1.96 * forecast_pred$se
upper_95 <- forecast_pred$pred + 1.96 * forecast_pred$se

# Forecast summary
forecast_df <- data.frame(
  Period = 1:forecast_horizon,
  Forecast = as.numeric(forecast_pred$pred),
  SE = as.numeric(forecast_pred$se),
  Lower_95 = as.numeric(lower_95),
  Upper_95 = as.numeric(upper_95)
)

cat("\n=== FORECAST SUMMARY (First 10 periods) ===\n")
print(head(forecast_df, 52))
forecast_values <- as.numeric(forecast_df$mean)
accuracy(forecast_values ,model=best_model)

################################################################################
# STEP 12: AUTO.ARIMA WITH SEASONAL COMPONENTS
################################################################################

cat("\n=== AUTO.ARIMA WITH SEASONAL OPTION ===\n")

# Allow auto.arima to consider seasonal models
auto_model_seasonal <- auto.arima(apple_ts, seasonal=TRUE, 
                                  stepwise=FALSE, approximation=FALSE,
                                  max.P=2, max.Q=2, max.D=1)
summary(auto_model_seasonal)

cat("\n=== COMPARISON: Manual vs. Auto ===\n")
cat("Manual Selection:", best_model_name, "- AIC:", round(best_model$aic, 2), "\n")
cat("Auto Selection:  ", 
    paste0("ARIMA(", auto_model_seasonal$arma[1], ",", 
           auto_model_seasonal$arma[6], ",", auto_model_seasonal$arma[2],
           ")×(", auto_model_seasonal$arma[3], ",", 
           auto_model_seasonal$arma[7], ",", auto_model_seasonal$arma[4],
           ")_", frequency(apple_ts), ")"),
    " - AIC:", round(auto_model_seasonal$aic, 2), "\n")

################################################################################
# STEP 13: FINAL SUMMARY REPORT
################################################################################

cat("\n")
cat("================================================================================\n")
cat("           SEASONAL ARIMA ANALYSIS SUMMARY REPORT                              \n")
cat("                    Apple Stock (AAPL) Case Study                              \n")
cat("================================================================================\n\n")

cat("DATA INFORMATION:\n")
cat("  - Total Observations:", length(apple_ts), "\n")
cat("  - Seasonal Period (S):", S, "\n")
cat("  - Mean Price: $", round(mean(apple_ts, na.rm=TRUE), 2), "\n")
cat("  - Price Range: $", round(min(apple_ts), 2), "to $", 
    round(max(apple_ts), 2), "\n\n")

cat("STATIONARITY & DIFFERENCING:\n")
cat("  - Original Series: ADF p-value =", round(adf_original$p.value, 4), "\n")
cat("  - After First Diff: ADF p-value =", round(adf_diff1$p.value, 4), "\n")
cat("  - After Seasonal Diff: ADF p-value =", round(adf_diff_seasonal$p.value, 4), "\n")
cat("  - After Both Diffs: ADF p-value =", round(adf_diff_both$p.value, 4), "\n\n")

cat("SEASONALITY ASSESSMENT:\n")
if(exists("seasonal_var") && exists("overall_var")) {
  cat("  - Seasonal variance ratio:", round(seasonal_var/overall_var, 4), "\n")
  if(seasonal_var/overall_var > 0.01) {
    cat("  - Conclusion: Seasonality present\n\n")
  } else {
    cat("  - Conclusion: Weak/No seasonality\n\n")
  }
} else {
  cat("  - Check seasonal means plot\n\n")
}

cat("BEST MODEL SELECTED:", best_model_name, "\n")
cat("  - AIC:", round(best_model$aic, 2), "\n")
cat("  - Ljung-Box Test p-value:", round(lb_test$p.value, 4), "\n")
cat("  - Residuals White Noise:", ifelse(lb_test$p.value > 0.05, "YES", "NO"), "\n\n")

cat("FORECAST:\n")
cat("  - Horizon:", forecast_horizon, "periods\n")
cat("  - Last Observed: $", round(tail(apple_ts, 1), 2), "\n")
cat("  - 1-step Forecast: $", round(forecast_pred$pred[1], 2), "\n")
cat("  - 95% CI: [$", round(lower_95[1], 2), ", $", 
    round(upper_95[1], 2), "]\n\n")

cat("KEY FINDINGS:\n")
cat("  - Trend:", ifelse(adf_original$p.value > 0.05, "Present", "Absent"), "\n")



cat("  - Seasonality:", ifelse(exists("seasonal_var") && seasonal_var/overall_var > 0.01, 
                               "Detected", "Weak/Absent"), "\n")
cat("  - Best Approach:", ifelse(grepl("×", best_model_name), 
                                 "Seasonal ARIMA", "Non-seasonal ARIMA"), "\n\n")

cat("================================================================================\n")
cat("Analysis completed following:\n")
cat("University of Ruhuna - MFM3113: Financial Time Series\n")
cat("Methodology: Seasonal ARIMA Model Specification, Fitting, and Checking\n")
cat("================================================================================\n")

cat("\n*** SEASONAL ARIMA ANALYSIS COMPLETE ***\n")























sarima_result <- sarima(apple_ts, p=0, d=1, q=1,                           
                                              P=0, D=1, Q=1, S=52)
################################################################################
# STEP 14: ADVANCED PLOTS AND OUTPUTS FOR CASE STUDY
################################################################################
library(ggplot2)
library(gridExtra)

# 1. apple_forecast_vs_actual.png
# We'll split the data into training and testing to show accuracy
train_size <- floor(0.9 * length(apple_ts))
train_ts <- subset(apple_ts, end = train_size)
test_ts <- subset(apple_ts, start = train_size + 1)

# Fit the best model on training data
fit_train <- Arima(train_ts, model = best_model) # best_model from your previous step
test_forecast <- forecast(fit_train, h = length(test_ts))

# Plotting
plot(test_forecast, main="Apple: Forecast vs Actual Comparison")
lines(test_ts, col="red", lwd=2)
legend("topleft", legend=c("Actual", "Forecast"), col=c("red", "blue"), lty=1)

# 2. apple_full_forecast_plot.png
# Full history + future forecast
final_fc <- forecast(best_model, h=52) # 1 year ahead
plot(final_fc, main="Full Apple Stock Forecast with Confidence Intervals", 
     xlab="Year", ylab="Price ($)", shadecols="oldstyle")

# 3. apple_forecast_errors.png
# Plotting residuals over time
checkresiduals(best_model) 
# Note: This also gives you the Ljung-Box test automatically

# 4. apple_one_year_forecast.png
autoplot(final_fc) + 
  ggtitle("One-Year Ahead Apple Stock Price Forecast") +
  theme_minimal()

# 5. apple_model_comparison_charts.png
# Compare AIC and MAPE of multiple models
model_comparison_plot <- ggplot(comparison, aes(x=reorder(Model, AIC), y=AIC, fill=AIC)) +
  geom_bar(stat="identity") +
  coord_flip() +
  labs(title="Model Comparison by AIC Score", x="Model Type", y="AIC Value") +
  theme_bw()
print(model_comparison_plot)

# 6. apple_rolling_window_errors.png
# Testing model stability over time
e <- tsCV(apple_ts, forecastfunction=Arima, order=c(1,1,1), h=1) # Example orders
plot(e, main="Rolling Window Forecast Errors", ylab="Error", col="darkred")
abline(h=0, lty=2)

# 7. apple_methods_comparison.png
# Comparing ARIMA vs Exponential Smoothing (ETS) or Mean
m_mean <- meanf(apple_ts, h=30)
m_rw <- rwf(apple_ts, h=30)
m_ets <- forecast(ets(apple_ts), h=30)

autoplot(apple_ts) +
  autolayer(m_mean, series="Mean", PI=FALSE) +
  autolayer(m_rw, series="Naive", PI=FALSE) +
  autolayer(final_fc, series="Best ARIMA", PI=FALSE) +
  autolayer(m_ets, series="ETS", PI=FALSE) +
  ggtitle("Comparison of Different Forecasting Methods") +
  guides(colour=guide_legend(title="Forecast Method"))

# 8. apple_sensitivity_analysis.png
# Checking how different p,d,q parameters affect the forecast
par(mfrow=c(2,2))
plot(forecast(Arima(apple_ts, order=c(0,1,0)), h=20), main="ARIMA(0,1,0)")
plot(forecast(Arima(apple_ts, order=c(2,1,0)), h=20), main="ARIMA(2,1,0)")
plot(forecast(Arima(apple_ts, order=c(0,1,2)), h=20), main="ARIMA(0,1,2)")
plot(forecast(Arima(apple_ts, order=c(1,1,1)), h=20), main="ARIMA(1,1,1)")


##############################################

################################################################################
# RESEARCH QUESTION 4: ACCURACY EVALUATION (RMSE, MAE, MAPE)
################################################################################

# Set the horizon (1 year = 252 trading days)
h_period <- 52

# Ensure we have enough data for the test set
n <- length(apple_ts)
train_end <- n - h_period

# Using window() is safer for ts objects
apple_train <- window(apple_ts, end = c(start(apple_ts)[1], train_end))
apple_test  <- window(apple_ts, start = c(start(apple_ts)[1], train_end + 1))

# Fit the model and generate forecast
# 'best_model' should be the object from your Step 9
fit_val <- Arima(apple_train, model = best_model)
fc_val  <- forecast(fit_val, h = h_period)

# Generate Accuracy Metrics
acc_metrics <- accuracy(fc_val, apple_train)
print(acc_metrics)
final_fit <- Arima(apple_ts, model = best_model)
final_fc <- forecast(final_fit, h = 52)

plot(fc_val, main="Forecast vs Actual")
lines(apple_test, col="red")
e <- tsCV(apple_ts, forecastfunction=Arima, order=best_model$arma[c(1,6,2)], h=1)
plot(e, type="h", main="Rolling Window Errors")
plot(forecast(Arima(apple_ts, order=c(0,1,1)), h=30))


!@#!@#!#!@#@!#!@#!@!@#!@#!@#!@#!@#!@#@!#!@#@!#!@#!@#!@#!@#!@#!#!@#!@#
  
  ################################################################################
# STEP 15: QUANTIFYING FORECAST ACCURACY (RESEARCH QUESTION 4)
################################################################################

# 1. Define the test period (assuming daily data, 252 trading days = 1 year)
h_period <- 52 
train_end <- length(apple_ts) - h_period
apple_train <- subset(apple_ts, end = train_end)
apple_test <- subset(apple_ts, start = train_end + 1)

# 2. Fit the identified 'best_model' structure to the training data
# We use the orders identified in your previous steps
fit_validation <- Arima(apple_train, model = best_model)

# 3. Generate the one-year-ahead forecast
forecast_validation <- forecast(fit_validation, h = h_period)

# 4. Calculate Accuracy Metrics: RMSE, MAE, MAPE
accuracy_metrics <- accuracy(forecast_validation, apple_test)

cat("\n=== ONE-YEAR-AHEAD FORECAST ACCURACY ===\n")
print(accuracy_metrics)

# Extract specific values for your report
rmse_val <- accuracy_metrics[2, "RMSE"]
mae_val  <- accuracy_metrics[2, "MAE"]
mape_val <- accuracy_metrics[2, "MAPE"]

cat(paste("\nAccuracy Summary for Research Question 4:"),
    paste("\n- Root Mean Squared Error (RMSE):", round(rmse_val, 4)),
    paste("\n- Mean Absolute Error (MAE):", round(mae_val, 4)),
    paste("\n- Mean Absolute Percentage Error (MAPE):", round(mape_val, 2), "%\n"))

# Ensure the model is re-fitted to the full dataset before forecasting
final_fit <- Arima(apple_ts, model = best_model)
final_fc <- forecast(final_fit, h = 52) # Use 52 for weekly or 252 for daily
plot(final_fc)









