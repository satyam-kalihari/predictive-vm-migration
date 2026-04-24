package com.vmmigration;

import ch.qos.logback.classic.Level;
import org.cloudsimplus.brokers.DatacenterBrokerSimple;
import org.cloudsimplus.cloudlets.Cloudlet;
import org.cloudsimplus.cloudlets.CloudletSimple;
import org.cloudsimplus.core.CloudSimPlus;
import org.cloudsimplus.datacenters.DatacenterSimple;
import org.cloudsimplus.hosts.Host;
import org.cloudsimplus.hosts.HostSimple;
import org.cloudsimplus.listeners.EventInfo;
import org.cloudsimplus.resources.Pe;
import org.cloudsimplus.resources.PeSimple;
import org.cloudsimplus.schedulers.cloudlet.CloudletSchedulerTimeShared;
import org.cloudsimplus.schedulers.vm.VmSchedulerTimeShared;
import org.cloudsimplus.utilizationmodels.UtilizationModelDynamic;
import org.cloudsimplus.utilizationmodels.UtilizationModelFull;
import org.cloudsimplus.vms.Vm;
import org.cloudsimplus.vms.VmSimple;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.nio.file.Path;
import java.util.*;

/**
 * PredictiveMainSimulation.java
 * Phase 5: Smart simulation with ML-based proactive migration.
 * Run this AFTER the SageMaker endpoint is deployed.
 */
public class PredictiveMainSimulation {

    private static final int NUM_HOSTS  = 20;
    private static final int NUM_VMS    = 120;
    private static final int NUM_CLOUDLETS = 600;  // 5 tasks per VM — sustained load
    private static final int HOST_MIPS  = 1000;
    private static final int HOST_CORES = 2;       // reduced from 4
    private static final int HOST_RAM_MB= 2048;     // reduced from 4096
    private static final long HOST_BW   = 10000;
    private static final long HOST_STORAGE = 100_000;
    private static final int VM_MIPS    = 500;
    private static final int VM_CORES   = 1;
    private static final int VM_RAM_MB  = 512;
    private static final long VM_BW     = 1000;
    private static final long VM_STORAGE= 10000;
    private static final long CLOUDLET_LENGTH = 50_000; // balanced for reasonable runtime

    private static final String OUTPUT_CSV =
        Path.of("..", "results", "predictive_run.csv").toString();

    private static DataCollector collector;
    private static PredictiveMigration policy;
    private static List<Host> hostList;
    private static DatacenterSimple datacenter;
    private static long slaViolations = 0;
    private static int tickCount = 0;

    public static void main(String[] args) throws Exception {
        // Suppress noisy CloudSim warnings (RAM/BW exhaustion spam)
        ((ch.qos.logback.classic.Logger) LoggerFactory.getLogger("org.cloudsimplus")).setLevel(Level.ERROR);

        System.out.println("===== Phase 5: Predictive Simulation Starting =====");

        // Initialize SageMaker client
        SageMakerClient sageMaker = new SageMakerClient();
        policy = new PredictiveMigration(sageMaker, 0.75);

        // Create simulation
        CloudSimPlus simulation = new CloudSimPlus();
        simulation.terminateAt(5000); // cap at 5000 simulated seconds
        collector = new DataCollector(OUTPUT_CSV);
        hostList = createHosts();

        datacenter = new DatacenterSimple(simulation, hostList);
        datacenter.setSchedulingInterval(10);

        DatacenterBrokerSimple broker = new DatacenterBrokerSimple(simulation);
        broker.submitVmList(createVms());
        broker.submitCloudletList(createCloudlets(broker));

        simulation.addOnClockTickListener(PredictiveMainSimulation::onClockTick);

        System.out.println("Smart simulation running with ML predictions...");
        simulation.start();

        collector.close();
        sageMaker.close();

        System.out.println("\n===== Phase 5 Complete! =====");
        System.out.println("Total migrations triggered: " + policy.getTotalMigrations());
        System.out.println("Overload events prevented:  " + policy.getPreventedOverloads());
        System.out.println("SLA violations detected:    " + slaViolations);
    }

    private static void onClockTick(EventInfo evt) {
        tickCount++;
        if (tickCount % 10 != 0) return; // check every 10 ticks

        System.out.println("\n--- Clock: " + evt.getTime() + "s ---");
        collector.record(evt.getTime(), hostList);
        for (Host host : hostList) {
            // Check for actual SLA violation (CPU > 90%)
            if (host.getCpuPercentUtilization() > 0.9) {
                slaViolations++;
            }
            // Ask ML model if we should migrate
            if (policy.shouldMigrate(host)) {
                Vm victim = policy.selectVictimVm(host);
                Host target = policy.selectTargetHost(host, victim, hostList);
                if (victim != null && target != null) {
                    datacenter.requestVmMigration(victim, target);
                    policy.recordMigration();
                }
            }
        }
    }

    // (createHosts, createVms, createCloudlets methods are identical to MainSimulation.java)
    private static List<Host> createHosts() {
        List<Host> list = new ArrayList<>();
        for (int i = 0; i < NUM_HOSTS; i++) {
            List<Pe> peList = new ArrayList<>();
            for (int j = 0; j < HOST_CORES; j++) peList.add(new PeSimple(HOST_MIPS));
            Host h = new HostSimple(HOST_RAM_MB, HOST_BW, HOST_STORAGE, peList);
            h.setVmScheduler(new VmSchedulerTimeShared());
            list.add(h);
        }
        return list;
    }
    private static List<Vm> createVms() {
        List<Vm> list = new ArrayList<>();
        for (int i = 0; i < NUM_VMS; i++) {
            Vm vm = new VmSimple(VM_MIPS, VM_CORES);
            vm.setRam(VM_RAM_MB).setBw(VM_BW).setSize(VM_STORAGE);
            vm.setCloudletScheduler(new CloudletSchedulerTimeShared());
            list.add(vm);
        }
        return list;
    }
    private static List<Cloudlet> createCloudlets(DatacenterBrokerSimple broker) {
        List<Cloudlet> list = new ArrayList<>();
        Random rand = new Random(42);
        for (int i = 0; i < NUM_CLOUDLETS; i++) {
            UtilizationModelDynamic cpuUtil = new UtilizationModelDynamic(0.5);
            cpuUtil.setMaxResourceUtilization(1.0);
            cpuUtil.setUtilizationUpdateFunction(um ->
                um.getUtilization() + um.getTimeSpan() * (0.03 + rand.nextDouble() * 0.04)
            );

            Cloudlet cloudlet = new CloudletSimple(CLOUDLET_LENGTH, 1, cpuUtil);
            cloudlet.setFileSize(300).setOutputSize(300);
            cloudlet.setUtilizationModelRam(new UtilizationModelFull());
            list.add(cloudlet);
        }
        return list;
    }
}