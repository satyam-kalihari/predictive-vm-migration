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
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * MainSimulation.java
 * Phase 1: Vanilla simulation to collect training data.
 * Run this first to generate the CSV for ML training.
 */
public class MainSimulation {

    // ── DATA CENTER PARAMETERS ──────────────────────────────────
    private static final int NUM_HOSTS    = 20;
    private static final int NUM_VMS      = 120;  // 6 VMs per host on avg
    private static final int NUM_CLOUDLETS= 600;  // 5 tasks per VM — sustained load

    // Host specs intentionally tight to create realistic contention.
    private static final int HOST_MIPS   = 1000;
    private static final int HOST_CORES  = 2;     // reduced from 4 → more contention
    private static final int HOST_RAM_MB = 2048;   // reduced from 4096 → tighter RAM
    private static final long HOST_BW    = 10000;
    private static final long HOST_STORAGE = 100_000;

    private static final int VM_MIPS   = 500;
    private static final int VM_CORES  = 1;
    private static final int VM_RAM_MB = 512;
    private static final long VM_BW    = 1000;
    private static final long VM_STORAGE = 10000;
    private static final long CLOUDLET_LENGTH = 50_000; // balanced for reasonable runtime

    private static final String OUTPUT_CSV =
        Path.of("..", "results", "training_data.csv").toString();
    private static DataCollector collector;
    private static List<Host> simulationHosts;

    public static void main(String[] args) throws IOException {
        // Suppress noisy CloudSim warnings (RAM/BW exhaustion spam)
        ((ch.qos.logback.classic.Logger) LoggerFactory.getLogger("org.cloudsimplus")).setLevel(Level.ERROR);

        System.out.println("===== Starting Phase 1: Data Collection Simulation =====");

        // 1. Create simulation engine
        CloudSimPlus simulation = new CloudSimPlus();
        simulation.terminateAt(5000); // cap at 5000 simulated seconds

        // 2. Create data collector
        collector = new DataCollector(OUTPUT_CSV);

        // 3. Create hosts
        List<Host> hostList = createHosts();
        simulationHosts = hostList;

        // 4. Create datacenter with the hosts
        DatacenterSimple datacenter = new DatacenterSimple(simulation, hostList);
        datacenter.setSchedulingInterval(10); // collect data every 10 seconds

        // 5. Create broker (manages VMs and tasks)
        DatacenterBrokerSimple broker = new DatacenterBrokerSimple(simulation);

        // 6. Create and submit VMs
        List<Vm> vmList = createVms();
        broker.submitVmList(vmList);

        // 7. Create and submit cloudlets (workloads)
        List<Cloudlet> cloudletList = createCloudlets(broker);
        broker.submitCloudletList(cloudletList);

        // 8. Register a listener to collect data at every clock tick
        simulation.addOnClockTickListener(MainSimulation::onClockTick);

        // 9. Start simulation
        System.out.println("Simulation running... (this takes ~2 minutes)");
        simulation.start();

        // 10. Close CSV writer
        collector.close();
        System.out.println("===== Phase 1 Complete. CSV saved! =====");
    }

    /** Called every 10 simulated seconds — records all host metrics */
    private static void onClockTick(EventInfo evt) {
        if (collector == null || simulationHosts == null || simulationHosts.isEmpty()) {
            return;
        }
        if (((long) evt.getTime()) % 10 != 0) {
            return;
        }
        collector.record(evt.getTime(), simulationHosts);
    }

    /** Creates 50 physical host objects */
    private static List<Host> createHosts() {
        List<Host> list = new ArrayList<>();
        for (int i = 0; i < NUM_HOSTS; i++) {
            List<Pe> peList = new ArrayList<>();
            for (int j = 0; j < HOST_CORES; j++) {
                peList.add(new PeSimple(HOST_MIPS));
            }
            Host host = new HostSimple(HOST_RAM_MB, HOST_BW, HOST_STORAGE, peList);
            host.setVmScheduler(new VmSchedulerTimeShared());
            list.add(host);
        }
        return list;
    }

    /** Creates 250 VM objects */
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

    /** Creates long-running cloudlets with sustained high utilization */
    private static List<Cloudlet> createCloudlets(DatacenterBrokerSimple broker) {
        List<Cloudlet> list = new ArrayList<>();
        Random rand = new Random(42); // fixed seed for reproducibility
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
