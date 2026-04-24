package com.vmmigration;

import org.cloudsimplus.hosts.Host;
import org.cloudsimplus.vms.Vm;

import java.util.*;

/**
 * PredictiveMigration.java
 * Custom migration policy using ML predictions.
 * Called every 10 simulated seconds for each host.
 */
public class PredictiveMigration {

    private final SageMakerClient sageMaker;
    private final double THRESHOLD;

    // Store last 3 readings per host for lag features
    private final Map<Long, double[]> cpuHistory = new HashMap<>();
    private final Map<Long, double[]> ramHistory = new HashMap<>();

    // Metrics tracking
    private int totalMigrations = 0;
    private int preventedOverloads = 0;

    public PredictiveMigration(SageMakerClient client, double threshold) {
        this.sageMaker = client;
        this.THRESHOLD = threshold;
    }

    /**
     * Main decision method — called for every host at every tick.
     * Returns true if migration should be triggered.
     */
    public boolean shouldMigrate(Host host) {
        long hostId = host.getId();

        // Get current metrics
        double cpu = host.getCpuPercentUtilization() * 100.0;
        double ram = host.getRam().getCapacity() > 0
            ? (host.getRamUtilization() * 100.0) / host.getRam().getCapacity()
            : 0.0;
        double bw  = host.getBw().getCapacity() > 0
            ? (host.getBwUtilization() * 100.0) / host.getBw().getCapacity()
            : 0.0;
        int    vms = host.getVmList().size();

        // Update history (rolling window of 3)
        double[] cpuHist = cpuHistory.getOrDefault(hostId, new double[]{cpu, cpu, cpu});
        double[] ramHist = ramHistory.getOrDefault(hostId, new double[]{ram, ram, ram});

        double cpuLag1  = cpuHist[0];
        double cpuLag2  = cpuHist[1];
        double ramLag1  = ramHist[0];
        double cpuDelta = cpu - cpuLag1;
        double ramDelta = ram - ramLag1;
        double cpuAvg3  = (cpu + cpuLag1 + cpuLag2) / 3.0;

        // Update history for next call
        cpuHistory.put(hostId, new double[]{cpu, cpuLag1, cpuLag2});
        ramHistory.put(hostId, new double[]{ram, ramLag1, ramHist[0]});

        // Call SageMaker endpoint for prediction
        double overloadProb = sageMaker.getOverloadProbability(
            cpu, ram, bw, vms, cpuLag1, cpuLag2, ramLag1, cpuDelta, ramDelta, cpuAvg3
        );

        System.out.printf(
            "  Host %d | CPU=%.1f%% RAM=%.1f%% | Overload Prob=%.3f%s%n",
            hostId, cpu, ram, overloadProb,
            overloadProb > THRESHOLD ? " --> MIGRATION TRIGGERED" : ""
        );

        if (overloadProb > THRESHOLD) {
            preventedOverloads++;
            return true;
        }
        return false;
    }

    /** Selects the least critical VM to migrate from overloaded host */
    public Vm selectVictimVm(Host host) {
        return host.getVmList().stream()
            .min(Comparator.comparingDouble(vm ->
                vm.getCpuPercentUtilization()))
            .orElse(null);
    }

    /** Selects the best target host for migration */
    public Host selectTargetHost(Host source, Vm vm, List<? extends Host> allHosts) {
        return allHosts.stream()
            .filter(h -> h.getId() != source.getId())
            .filter(h -> h.getCpuPercentUtilization() < 0.5)  // less than 50% busy
            .filter(h -> h.getRam().getAvailableResource() > vm.getRam().getCapacity())
            .min(Comparator.comparingDouble(Host::getCpuPercentUtilization))
            .orElse(null);
    }

    public int getTotalMigrations()   { return totalMigrations; }
    public int getPreventedOverloads(){ return preventedOverloads; }
    public void recordMigration()     { totalMigrations++; }
}
