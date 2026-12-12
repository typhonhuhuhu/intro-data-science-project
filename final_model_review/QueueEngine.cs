using System;
using System.IO;

// Input is sorted by jurisdiction, arrival second and stable row sequence.
// The label and evaluation quarter are read only by the outcome aggregator.
public static class QueueEngine {
    static int[] arrivals, regions, periods, labels, free, heap, waits;
    static double[][] points;
    static int n;
    const int Seed = 91351;

    static bool Higher(int a, int b, double[] priority) {
        return priority[a] > priority[b] || (priority[a] == priority[b] && a < b);
    }

    static int Sim(int seconds, int servers, double[] priority, Random choose, int[] peak) {
        int maxPeak = 0;
        int lo = 0;
        for (int hi = 1; hi <= n; hi++) {
            if (hi < n && regions[hi] == regions[lo]) continue;
            for (int k = 0; k < servers; k++) free[k] = arrivals[lo];
            int count = 0, next = lo, lastDispatch = arrivals[lo];
            while (next < hi || count != 0) {
                int staff = 0;
                for (int k = 1; k < servers; k++) if (free[k] < free[staff]) staff = k;
                int clock = Math.Max(lastDispatch, free[staff]);
                if (count == 0 && arrivals[next] > clock) clock = arrivals[next];
                lastDispatch = clock;
                while (next < hi && arrivals[next] <= clock) {
                    if (choose != null) { heap[count++] = next++; continue; }
                    int child = count++;
                    int row = next++;
                    while (child > 0) {
                        int parent = (child - 1) / 2;
                        if (!Higher(row, heap[parent], priority)) break;
                        heap[child] = heap[parent];
                        child = parent;
                    }
                    heap[child] = row;
                }
                if (count > maxPeak) maxPeak = count;
                int picked;
                if (choose != null) {
                    int slot = choose.Next(count);
                    picked = heap[slot];
                    heap[slot] = heap[--count];
                } else {
                    picked = heap[0];
                    int replacement = heap[--count];
                    int parent = 0;
                    for (int child = 1; child < count; child = parent * 2 + 1) {
                        if (child + 1 < count && Higher(heap[child + 1], heap[child], priority)) child++;
                        if (!Higher(heap[child], replacement, priority)) break;
                        heap[parent] = heap[child];
                        parent = child;
                    }
                    if (count != 0) heap[parent] = replacement;
                }
                int end = clock + seconds;
                if (arrivals[picked] > clock) throw new InvalidOperationException("Dispatch before arrival");
                free[staff] = end;
                waits[picked] = end - arrivals[picked];
                int p = periods[picked];
                if (p >= 0 && count + 1 > peak[p]) peak[p] = count + 1;
            }
            lo = hi;
        }
        return maxPeak;
    }

    static void Invariant() {
        n = 5;
        arrivals = new [] { 0, 1, 2, 3, 3 };
        regions = new [] { 0, 0, 0, 1, 1 };
        periods = new [] { 0, 0, 0, 1, 1 };
        waits = new int[n]; heap = new int[n]; free = new int[3];
        int[] peak = new int[2];
        Sim(60, 1, new [] { 0.0, 1.0, 2.0, 0.0, 0.0 }, null, peak);
        int[] expected = { 60, 179, 118, 60, 120 };
        for (int i = 0; i < n; i++) if (waits[i] != expected[i]) throw new Exception("Case: nonpreemption, future arrivals, ties, county");
        Sim(60, 2, new double[n], null, peak);
        expected = new [] { 60, 60, 118, 60, 60 };
        for (int i = 0; i < n; i++) if (waits[i] != expected[i]) throw new Exception("Case: two reviewers");
        for (int seed = 0; seed < 200; seed++) {
            Sim(60, 1, null, new Random(seed), peak);
            if (waits[0] != 60 || waits[1] + waits[2] != 297) throw new Exception("Case: random eligibility");
        }
        arrivals = new [] { 0, 300, 300, 300, 360 };
        regions = new [] { 0, 0, 0, 0, 0 };
        Sim(60, 2, new double[n], null, peak);
        expected = new [] { 60, 60, 60, 120, 60 };
        for (int i = 0; i < n; i++) if (waits[i] != expected[i]) throw new Exception("Case: multiple reviewers after idle gap");
        Console.WriteLine("Synthetic case checks passed");
    }

    static void WriteInt(BinaryWriter writer, int[] values) {
        foreach (int value in values) writer.Write(value);
    }

    // MC outputs include exact threshold/exceedance counts and seconds sum.
    // Histograms use whole-minute bins and are pooled across seeds.
    static void MonteCarlo(string folder, int service, int staff, int repeats, int maxCounty, int finish, bool detailed) {
        string token = service + "_" + staff;
        int bins = maxCounty * service + 2;
        double[] randomPriority = new double[n];
        for (int mode = 0; mode < 2; mode++) {
            string tag = mode == 0 ? "random_choice" : "random_fixed";
            int[] hit30 = detailed ? new int[n] : null;
            int[] hist = new int[4 * bins];
            int[] peak = new int[2];
            using (var output = new BinaryWriter(File.Create(Path.Combine(folder, tag + "_" + token + ".bin")))) {
                output.Write(bins);
                for (int rep = 0; rep < repeats; rep++) {
                    var rng = new Random(Seed + rep * 1009 + 1701 * mode);
                    if (mode == 1) for (int i = 0; i < n; i++) randomPriority[i] = rng.NextDouble();
                    peak[0] = peak[1] = 0;
                    int maxPeak=Sim(service * 60, staff, mode == 1 ? randomPriority : null, mode == 0 ? rng : null, peak);
                    var tallies = new long[4, 8];
                    for (int i = 0; i < n; i++) {
                        if (periods[i] < 0) continue;
                        int group = periods[i]*2 + labels[i], w = waits[i];
                        tallies[group, 0] += w;
                        if (w <= 900) tallies[group, 1]++;
                        if (w <= 1800) { tallies[group, 2]++; if (hit30 != null) hit30[i]++; }
                        if (w <= 3600) tallies[group, 3]++;
                        if (w > 7200) tallies[group, 4]++;
                        if (arrivals[i] + w >= finish) tallies[group, 5]++;
                        if (arrivals[i] + w - service * 60 >= finish) tallies[group, 6]++;
                        tallies[group, 7]++;
                        if (w < service*60 || w/60 >= bins) throw new InvalidOperationException(
                            "Unexpected wait: " + w + " at row " + i + " service " + service + " staff " + staff);
                        hist[group * bins + w/60]++;
                    }
                    foreach (long v in tallies) output.Write(v);
                    WriteInt(output, peak);
                    output.Write(maxPeak);
                }
                WriteInt(output, hist);
                if (hit30 != null) WriteInt(output, hit30);
            }
        }
    }

    public static void Main(string[] args) {
        try { Run(args); }
        catch (Exception error) {
            Console.Error.WriteLine(error.GetType().FullName);
            Console.Error.WriteLine(error.Message);
            Console.Error.WriteLine(error.StackTrace);
            Environment.ExitCode = 1;
        }
    }

    static void Run(string[] args) {
        Invariant();
        if (args.Length == 0) return;
        string file = args[0], dest = args[1];
        int repeats = int.Parse(args[2]);
        bool commonOnly = args[3] == "common";
        int cutoff;
        using (var input = new BinaryReader(File.OpenRead(file))) {
            n = input.ReadInt32(); cutoff = input.ReadInt32();
            arrivals = new int[n]; regions = new int[n]; periods = new int[n]; labels = new int[n];
            points = new double[5][];
            for (int k = 0; k < points.Length; k++) points[k] = new double[n];
            for (int i = 0; i < n; i++) {
                arrivals[i] = input.ReadInt32(); regions[i] = input.ReadInt32();
                periods[i] = input.ReadInt32(); labels[i] = input.ReadInt32();
                for (int k = 0; k < 3; k++) points[k][i] = input.ReadDouble(); // history, model, archive/retrained logistic
                points[3][i] = arrivals[i];
                double p = Math.Max(0.000001, Math.Min(0.999999, points[1][i]));
                points[4][i] = Math.Log(p/(1.0-p)) - (arrivals[i]-arrivals[0])/3600.0;
            }
            if (input.BaseStream.Position != input.BaseStream.Length) throw new InvalidDataException();
        }
        int maxCounty = 0, first = 0;
        for (int i = 1; i <= n; i++)
            if (i == n || regions[i] != regions[first]) { maxCounty = Math.Max(maxCounty, i-first); first = i; }
        waits = new int[n]; heap = new int[maxCounty]; free = new int[3];
        string[] names = { "history", "model", "logistic", "LIFO", "score_age", "FIFO" };
        foreach (int service in new [] { 15, 5, 10, 20, 30 }) {
            for (int staff = 1; staff <= 3; staff++) {
                bool main = service == 15 && staff == 1;
                if (commonOnly && !main) continue;
                string token = service + "_" + staff;
                for (int k = 0; k < names.Length; k++) {
                    int[] peak = new int[2];
                    int largest = Sim(service*60, staff, k==5 ? new double[n] : points[k], null, peak);
                    using (var output = new BinaryWriter(File.Create(Path.Combine(dest, names[k]+"_"+token+".bin")))) {
                        output.Write(largest); WriteInt(output, peak); WriteInt(output, waits);
                    }
                }
                MonteCarlo(dest, service, staff, repeats, maxCounty, cutoff, main);
                Console.WriteLine("Queue checked: service {0}, staff {1}, 2 x {2} seeds, scope {3}", service, staff, repeats, args[3]);
            }
        }
    }
}
