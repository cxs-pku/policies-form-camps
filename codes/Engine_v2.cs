// Build with the Windows .NET Framework C# compiler. The Python entry point
// provides the input, compiles this helper in the work directory and reads its CSVs.
using System;
using System.IO;
using System.Linq;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;

class Engine {
    sealed class Rng {
        ulong x;
        public Rng(long seed) { x=(ulong)seed; }
        public ulong Next() {
            x += 0x9E3779B97F4A7C15UL;
            ulong z=x;
            z=(z^(z>>30))*0xBF58476D1CE4E5B9UL;
            z=(z^(z>>27))*0x94D049BB133111EBUL;
            return z^(z>>31);
        }
        public double Uniform() { return (Next()>>11)*(1.0/9007199254740992.0); }
        public void Shuffle(int[] a) {
            for (int j=a.Length-1;j>0;j--) {
                int k=(int)(Uniform()*(j+1)); int t=a[k]; a[k]=a[j]; a[j]=t;
            }
        }
    }
    static int n,m;
    static double beta;
    static int[] a,b,sign,order,rank,suffix,field,bestSpins;
    static int[][] adj,incident;
    static int best,visits,limit; static double seconds;
    static Stopwatch solver;
    static int[] Range(int count) { return Enumerable.Range(0,count).ToArray(); }
    static void Graph() {
        var ns=Range(n).Select(i=>new List<int>()).ToArray();
        var es=Range(n).Select(i=>new List<int>()).ToArray();
        for(int e=0;e<m;e++){ns[a[e]].Add(b[e]);ns[b[e]].Add(a[e]);es[a[e]].Add(e);es[b[e]].Add(e);}
        adj=ns.Select(x=>x.ToArray()).ToArray();incident=es.Select(x=>x.ToArray()).ToArray();
    }
    static int Unsatisfied(int[] spin) {
        int u=0;for(int e=0;e<m;e++) if(sign[e]*spin[a[e]]*spin[b[e]]<0)u++; return u;
    }
    // A feasible spin assignment gives an upper bound.
    static void Witness(Rng rng) {
        bestSpins=Enumerable.Repeat(1,n).ToArray();best=Unsatisfied(bestSpins);
        int[] ord=Range(n);
        for(int trial=0;trial<14 && best>0;trial++) {
            int[] x=trial%4==0?(int[])bestSpins.Clone():Range(n).Select(i=>rng.Uniform()<0.5?-1:1).ToArray();
            int[] h=new int[n];
            for(int e=0;e<m;e++){h[a[e]]+=sign[e]*x[b[e]];h[b[e]]+=sign[e]*x[a[e]];}
            int u=Unsatisfied(x);
            for(int sweep=0;sweep<64;sweep++){
                rng.Shuffle(ord);double temp=1.8*(1.0-sweep/64.0)+0.04;
                foreach(int i in ord){
                    int delta=x[i]*h[i];
                    if(delta>0 && rng.Uniform()>=Math.Exp(-2.0*delta/temp)) continue;
                    x[i]=-x[i];u+=delta;
                    for(int j=0;j<adj[i].Length;j++) h[adj[i][j]]+=2*x[i]*sign[incident[i][j]];
                    if(u<best){best=u;bestSpins=(int[])x.Clone();}
                }
            }
        }
    }
    // Edge-disjoint odd-sign cycles in the undecided suffix each cost one edge.
    static int CycleBound(int depth,Rng rng,int attempts) {
        int[] bad=Range(m).Where(e=>rank[a[e]]>=depth&&rank[b[e]]>=depth&&sign[e]*bestSpins[a[e]]*bestSpins[b[e]]<0).ToArray();
        int result=0;int[] prev=new int[n], queue=new int[n];
        for(int trial=0;trial<attempts;trial++){
            bool[] used=new bool[m];rng.Shuffle(bad); int packed=0;
            foreach(int e in bad){
                for(int j=0;j<n;j++)prev[j]=-1;
                int head=0,tail=1;queue[0]=a[e];prev[a[e]]=-2;
                while(head<tail && prev[b[e]]==-1){
                    int i=queue[head++];
                    for(int k=0;k<adj[i].Length;k++){
                        int j=adj[i][k],f=incident[i][k];
                        if(rank[j]<depth||prev[j]!=-1||used[f]||sign[f]*bestSpins[i]*bestSpins[j]<0)continue;
                        prev[j]=f;queue[tail++]=j;
                    }
                }
                if(prev[b[e]]<0)continue;
                packed++;int v=b[e];
                while(v!=a[e]){int f=prev[v];used[f]=true;v=a[f]^b[f]^v;}
            }
            result=Math.Max(result,packed);
        }
        return result;
    }
    static int[] decidedNeighbors;
    // Enumerate one representative per global flip. The frontier lower bound
    // combines assigned edges, unavoidable boundary costs and residual cycles.
    static int Search(int d,int fixedCost,int[] assignment) {
        if(d==n){if(fixedCost<best){best=fixedCost;bestSpins=(int[])assignment.Clone();} return fixedCost;}
        int lb=fixedCost+suffix[d];
        for(int t=d;t<n;t++){int i=order[t], count=0;foreach(int j in adj[i]) if(rank[j]<d) count++;lb+=(count-Math.Abs(field[i]))/2;}
        if(lb>=best||visits>=limit||solver.Elapsed.TotalSeconds>=seconds)return lb;
        visits++;int p=order[d],first=bestSpins[p],answer=int.MaxValue;
        for(int branch=0;branch<(d==0?1:2);branch++){
            int v=branch==0?first:-first; assignment[p]=v;
            for(int k=0;k<adj[p].Length;k++)field[adj[p][k]]+=sign[incident[p][k]]*v;
            int lower=Search(d+1,fixedCost+(decidedNeighbors[p]-v*field[p])/2,assignment);
            for(int k=0;k<adj[p].Length;k++)field[adj[p][k]]-=sign[incident[p][k]]*v;
            answer=Math.Min(answer,lower);
            if(answer<=lb && best==lb)break;
        }
        return Math.Max(lb,answer);
    }
    static int Solve(long seed) {
        var rng=new Rng(seed);solver=Stopwatch.StartNew();Witness(rng);
        if(best==0)return 0;
        order=new int[n];rank=Enumerable.Repeat(n,n).ToArray();decidedNeighbors=new int[n];
        int[] touched=new int[n];
        for(int d=0;d<n;d++){
            int p=-1;for(int i=0;i<n;i++)if(rank[i]==n && (p<0 || touched[i]>touched[p]))p=i;
            order[d]=p;rank[p]=d;decidedNeighbors[p]=touched[p];foreach(int j in adj[p])touched[j]++;
        }
        suffix=new int[n+1];for(int d=n-1;d>=0;d--)suffix[d]=Math.Max(suffix[d+1],CycleBound(d,rng,d==0?24:2));
        field=new int[n];visits=0;
        return Math.Min(best,Search(0,0,new int[n]));
    }
    static double P(double local){return 1/(1+Math.Exp(-2.0*beta*local));}
    static byte[] Dynamics(long seed,int sweeps,double[] domestic) {
        var rng=new Rng(seed);int[] x=Range(n).Select(i=>rng.Uniform()<0.5?-1:1).ToArray();
        int[] perm=Range(n);int stride=(n+7)/8;
        byte[] bits=new byte[(sweeps+1)*stride];double[][] prob=new double[n][];
        for(int i=0;i<n;i++){
            int degree=adj[i].Length;
            prob[i]=new double[2*degree+1];
            for(int q=-degree;q<=degree;q++)prob[i][q+degree]=P(domestic[i]+q);
        }
        for(int t=0;t<=sweeps;t++){
            if(t>0){rng.Shuffle(perm);
                foreach(int i in perm){int h=0;for(int k=0;k<adj[i].Length;k++)h+=sign[incident[i][k]]*x[adj[i][k]];
                    x[i]=rng.Uniform()<prob[i][adj[i].Length+h]?1:-1;}
            }
            for(int i=0;i<n;i++)if(x[i]>0)bits[t*stride+i/8]|=(byte)(1<<(i%8));
        }
        return bits;
    }
    static int[] Ints(string line){return line.Split(' ').Select(int.Parse).ToArray();}
    public static void Main(string[] args) {
        CultureInfo.CurrentCulture=CultureInfo.InvariantCulture;
        using(var input=new StreamReader(args[0]))
        using(var states=new StreamWriter(args[1]))
        using(var bounds=new StreamWriter(args[2])) {
            string[] cfg=input.ReadLine().Split(' ');
            n=int.Parse(cfg[0]);m=int.Parse(cfg[1]);int sweeps=int.Parse(cfg[2]);
            limit=int.Parse(cfg[3]);seconds=int.Parse(cfg[4])/1000.0;
            beta=cfg.Length>5?double.Parse(cfg[5],CultureInfo.InvariantCulture):0.5;
            a=Ints(input.ReadLine());b=Ints(input.ReadLine());Graph();
            double[] domestic=input.ReadLine().Split(' ').Select(double.Parse).ToArray();
            int[] seeds=Ints(input.ReadLine());string line;
            states.WriteLine("config,replicate,seed,n,sweeps,encoding,states");
            bounds.WriteLine("config,solver_seed,lower,upper,witness,solver_s,nodes,dynamics_s,encoding_io_s,peak_process_mib");
            while((line=input.ReadLine())!=null){
                string[] parts=line.Split(' ');int seed=int.Parse(parts[1]);sign=parts[2].Select(c=>c=='-'?-1:1).ToArray();
                visits=0;int lower;double elapsed;
                if(parts.Length==6){
                    lower=int.Parse(parts[3]);best=int.Parse(parts[4]);
                    bestSpins=parts[5].Select(c=>c=='1'?1:-1).ToArray();elapsed=0;
                } else {lower=Solve(seed);elapsed=solver.Elapsed.TotalSeconds;}
                if(Unsatisfied(bestSpins)!=best||lower>best)throw new Exception("Invalid certificate");
                double dyn=0,io=0;
                for(int k=0;k<seeds.Length;k++){
                    var timer=Stopwatch.StartNew();byte[] data=Dynamics(seeds[k],sweeps,domestic);dyn+=timer.Elapsed.TotalSeconds;
                    timer.Restart();states.WriteLine("{0},{1},{2},{3},{4},base64_little_bit_order,{5}",parts[0],k,seeds[k],n,sweeps,Convert.ToBase64String(data));io+=timer.Elapsed.TotalSeconds;
                }
                bounds.WriteLine("{0},{1},{2},{3},{4},{5:R},{6},{7:R},{8:R},{9:F2}",parts[0],seed,lower,best,string.Concat(bestSpins.Select(v=>v>0?'1':'0')),elapsed,visits,dyn,io,Process.GetCurrentProcess().PeakWorkingSet64/1048576.0);
            }
        }
    }
}
