// Independent finite-temperature update for the main design and density scan.
// Compare complete paths with the records, with no reliance on solver output.
// The uniform stream and random visit order are part of the archived protocol.
using System;
using System.IO;
using System.Globalization;
using System.Collections.Generic;
using System.Security.Cryptography;
class ReplayAudit {
    static double Draw(ulong seed, ref ulong at) {
        unchecked {
            // SplitMix64, using direct access by sequence number.
            ulong a = seed + (++at) * 11400714819323198485UL;
            ulong b = (a ^ (a >> 30)) * 13787848793156543929UL;
            ulong c = (b ^ (b >> 27)) * 10723151780598845931UL;
            return ((c ^ (c >> 31)) >> 11) / 9007199254740992.0;
        }
    }
    static int[] Numbers(string s) {
        return Array.ConvertAll(s.Split(' '), int.Parse);
    }
    static void Main(string[] args) {
        CultureInfo.CurrentCulture=CultureInfo.InvariantCulture;
        using (StreamReader f=new StreamReader(args[0]))
        using (StreamWriter output=new StreamWriter(args[1])) {
            string[] d=f.ReadLine().Split(' ');
            int n=int.Parse(d[0]), m=int.Parse(d[1]), steps=int.Parse(d[2]);
            double inverse=double.Parse(d[5]);
            int[] left=Numbers(f.ReadLine()),right=Numbers(f.ReadLine());
            double[] h=Array.ConvertAll(f.ReadLine().Split(' '),double.Parse);
            foreach(double hi in h) if(hi!=0) throw new ArgumentException("Nonzero domestic field");
            int[] seeds=Numbers(f.ReadLine());
            string line;
            output.WriteLine("config,seed,states");
            while ((line=f.ReadLine())!=null) {
                string[] job=line.Split(' ');
                int[,] who=new int[n,6], complement=new int[n,6];
                int[] degree=new int[n];
                for(int i=0;i<m;i++) {
                    int l=left[i],r=right[i],x=job[2][i]=='-'?1:0;
                    who[l,degree[l]]=r;complement[l,degree[l]++]=x;
                    who[r,degree[r]]=l;complement[r,degree[r]++]=x;
                }
                foreach(int nn in degree) if(nn!=6) throw new ArgumentException("Degree must be six");
                // With a positive spin, cost is the number of neighbours
                // that prefer state 0. Evaluate both conditional weights.
                double[] chance=new double[7];
                for(int votes=0;votes<=6;votes++) {
                    double pos=Math.Exp(-2.0*inverse*(6-votes)),neg=Math.Exp(-2.0*inverse*votes);
                    chance[votes]=pos/(pos+neg);
                }
                foreach(int raw in seeds){
                    ulong key=(ulong)raw,index=0;
                    int[] order=new int[n],x=new int[n];
                    int bytes=(n+7)/8;
                    byte[] data=new byte[(steps+1)*bytes];
                    for(int i=0;i<n;i++) {
                        order[i]=i;x[i]=Draw(key,ref index)>=0.5?1:0;
                    }
                    for(int t=0;t<=steps;t++){
                        if(t!=0) {
                            for(int count=n;count>=2;count--) {
                                int draw=(int)Math.Floor(Draw(key,ref index)*count);
                                int tmp=order[draw];order[draw]=order[count-1];order[count-1]=tmp;
                            }
                            foreach(int site in order) {
                                int votes=0;
                                for(int a=0;a<6;a++) votes+=x[who[site,a]]^complement[site,a];
                                x[site]=Draw(key,ref index)<chance[votes]?1:0;
                            }
                        }
                        for(int j=0;j<n;j++)
                            if(x[j]!=0) data[t*bytes+j/8]|=(byte)(1<<(j%8));
                    }
                    output.WriteLine(job[0]+","+raw+","+Convert.ToBase64String(data));
                }
            }
        }
    }
}
