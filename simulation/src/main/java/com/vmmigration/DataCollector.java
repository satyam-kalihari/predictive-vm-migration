package com.vmmigration;

import org.cloudsimplus.hosts.Host;
import java.io.FileWriter;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

/**
 * DataCollector.java
 * Writes host resource metrics to a CSV file at every simulation clock event.
 * This CSV is later uploaded to S3 for SageMaker training.
 */
public class DataCollector {

    private final FileWriter writer;
    private final String outputPath;

    public DataCollector(String filePath) throws IOException {
        this.outputPath = filePath;
        final Path outputFile = Path.of(filePath);
        final Path parentDir = outputFile.getParent();
        if (parentDir != null) {
            Files.createDirectories(parentDir);
        }
        this.writer = new FileWriter(outputFile.toFile());
        // Write the header row of the CSV
        writer.write(
            "timestamp,host_id,cpu_util,ram_util," +
            "bw_util,vm_count,mips_allocated," +
            "cpu_mhz_used,is_overloaded\n");
    }

    /**
     * Called every simulation tick to record current host state.
     * @param clockTime  current simulation time (seconds)
     * @param hosts      list of all hosts in the data center
     */
    public void record(double clockTime, List<? extends Host> hosts) {
        for (Host host : hosts) {
            double cpuUtil = host.getCpuPercentUtilization() * 100.0;
            double ramUtil = host.getRam().getCapacity() > 0
                ? (host.getRamUtilization() * 100.0) / host.getRam().getCapacity()
                : 0.0;
            double bwUtil  = host.getBw().getCapacity() > 0
                ? (host.getBwUtilization() * 100.0) / host.getBw().getCapacity()
                : 0.0;
            int    vmCount = host.getVmList().size();
            double mipsCapacity  = host.getTotalMipsCapacity();
            double mipsUsed      = host.getTotalAllocatedMips();

            // Label: 1 = overloaded (CPU > 80% OR RAM > 80%), else 0
            int isOverloaded = (cpuUtil > 80.0 || ramUtil > 80.0) ? 1 : 0;

            try {
                writer.write(String.format(
                    "%.1f,%d,%.2f,%.2f,%.2f,%d,%.2f,%.2f,%d\n",
                    clockTime, host.getId(), cpuUtil, ramUtil,
                    bwUtil, vmCount, mipsCapacity, mipsUsed, isOverloaded
                ));
            } catch (IOException e) {
                System.err.println("Error writing CSV: " + e.getMessage());
            }
        }
    }

    public void close() throws IOException {
        writer.flush();
        writer.close();
        System.out.println("Data saved to: " + outputPath);
    }
}
