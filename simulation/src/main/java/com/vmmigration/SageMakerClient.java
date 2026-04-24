package com.vmmigration;

import software.amazon.awssdk.core.SdkBytes;
import software.amazon.awssdk.regions.Region;
import software.amazon.awssdk.services.sagemakerruntime.SageMakerRuntimeClient;
import software.amazon.awssdk.services.sagemakerruntime.model.InvokeEndpointRequest;
import software.amazon.awssdk.services.sagemakerruntime.model.InvokeEndpointResponse;

import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.Properties;

/**
 * SageMakerClient.java
 * Sends host metrics to the SageMaker endpoint and returns overload probability.
 * This is the 'telephone line' between CloudSim and the AI model.
 */
public class SageMakerClient {

    private final SageMakerRuntimeClient client;
    private final String endpointName;
    private static final double FALLBACK_PROBABILITY = 0.0;

    public SageMakerClient() throws Exception {
        // Load config from properties file
        Properties config = new Properties();
        try (InputStream is = getClass().getClassLoader()
                .getResourceAsStream("aws-config.properties")) {
            config.load(is);
        }

        this.endpointName = config.getProperty("sagemaker.endpoint.name");
        String region = config.getProperty("aws.region");

        // Create the SageMaker Runtime client
        // Uses credentials from AWS CLI configuration (~/.aws/credentials)
        this.client = SageMakerRuntimeClient.builder()
            .region(Region.of(region))
            .build();

        System.out.println("SageMaker client initialized for endpoint: " + endpointName);
    }

    /**
     * Calls the SageMaker endpoint with 10 host metrics.
     * @param cpuUtil    CPU utilization 0-100
     * @param ramUtil    RAM utilization 0-100
     * @param bwUtil     Bandwidth utilization 0-100
     * @param vmCount    Number of VMs on this host
     * @param cpuLag1    CPU one interval ago
     * @param cpuLag2    CPU two intervals ago
     * @param ramLag1    RAM one interval ago
     * @param cpuDelta   Change in CPU since last reading
     * @param ramDelta   Change in RAM since last reading
     * @param cpuAvg3    Rolling average CPU over 3 intervals
     * @return overload probability between 0.0 and 1.0
     */
    public double getOverloadProbability(
            double cpuUtil, double ramUtil, double bwUtil, int vmCount,
            double cpuLag1, double cpuLag2, double ramLag1,
            double cpuDelta, double ramDelta, double cpuAvg3) {

        // Build JSON payload matching what inference.py expects
        String payload = String.format(
            "{\"features\": [%.2f, %.2f, %.2f, %d, %.2f, %.2f, %.2f, %.2f, %.2f, %.2f]}",
            cpuUtil, ramUtil, bwUtil, vmCount,
            cpuLag1, cpuLag2, ramLag1, cpuDelta, ramDelta, cpuAvg3
        );

        try {
            InvokeEndpointRequest request = InvokeEndpointRequest.builder()
                .endpointName(endpointName)
                .contentType("application/json")
                .body(SdkBytes.fromString(payload, StandardCharsets.UTF_8))
                .build();

            InvokeEndpointResponse response = client.invokeEndpoint(request);
            String responseBody = response.body().asUtf8String();

            // Parse: {"overload_probability": 0.82, "prediction": 1}
            double prob = parseOverloadProbability(responseBody);
            return prob;

        } catch (Exception e) {
            System.err.println("SageMaker call failed: " + e.getMessage() + " — using fallback");
            return FALLBACK_PROBABILITY;
        }
    }

    /** Simple JSON parser to extract overload_probability value */
    private double parseOverloadProbability(String json) {
        try {
            // json looks like: {"overload_probability": 0.82, "prediction": 1}
            String key = "\"overload_probability\": ";
            int start = json.indexOf(key) + key.length();
            int end   = json.indexOf(',', start);
            if (end == -1) end = json.indexOf('}', start);
            return Double.parseDouble(json.substring(start, end).trim());
        } catch (Exception e) {
            return 0.0;
        }
    }

    public void close() {
        client.close();
    }
}
