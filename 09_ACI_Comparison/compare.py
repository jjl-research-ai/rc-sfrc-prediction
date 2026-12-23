"""Reproduce Tables S31-S32. Python 3.9+ standard library only.
The comparison evaluates the SI right-hand side of ACI 544.4R-18 (4.8)
as in the guide's worked example. It is not a code compliance check.
"""
import csv
from math import sqrt, isclose
from pathlib import Path
from statistics import mean, stdev
from collections import Counter

HERE = Path(__file__).resolve().parent
def read(name):
    with (HERE/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def save(name, rows):
    with (HERE/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        for row in rows:
            w.writerow({k:round(v,9) if isinstance(v,float) else v for k,v in row.items()})

def eq48(b,d,rho,fc,ft,f150,gamma_c=1.0,sigma_cp=0.0):
    # mm, MPa, reinforcement ratio as a fraction, result in kN.
    ks=min(2.0,1+sqrt(200/d))
    fut=0.37*f150
    stress=0.18*ks/gamma_c*(100*rho*(1+7.5*fut/ft)*fc)**(1/3)+0.15*sigma_cp
    return stress*b*d/1000

def scores(observed,pred):
    err=[y-x for x,y in zip(observed,pred)]
    ratio=[x/y for x,y in zip(observed,pred)]
    return dict(n=len(pred),mean_test_kN=mean(observed),mean_pred_kN=mean(pred),
                RMSE_kN=sqrt(mean(e*e for e in err)),MAE_kN=mean(map(abs,err)),
                mean_test_pred=mean(ratio),COV_pct=100*stdev(ratio)/mean(ratio),
                above_test=sum(e>0 for e in err))

def calculate():
    inputs=read("inputs.csv")
    assert len(set(r["beam_id"] for r in inputs))==len(inputs)==24
    assert list(Counter(r["mix_id"] for r in inputs).values())==[2]*12
    results=[]
    for r in inputs:
        b,d,rho_pct,fci,v,V,f150,c1,c2=(float(r[k]) for k in
            "b_mm d_mm rho_pct fc_beam_MPa v_test_MPa V_test_kN f150_MPa control_I_MPa control_II_MPa".split())
        assert isclose(v*b*d/1000,V,abs_tol=1e-7)
        fc=(c1+c2)/2
        rho=rho_pct/100
        ft=0.10*fc  # illustrative ratio in ACI 544.4R-18, pp. 17-18
        alt_ft=0.30*(fc-8)**(2/3)  # Bairan et al. (2021), Eq. (9), MPa
        assert 0<fc-8<=50
        lb=0.29*sqrt(fci)*b*d/1000
        e=eq48(b,d,rho,fc,ft,f150)
        results.append(dict(record_id=r["record_id"],beam_id=r["beam_id"],mix_id=r["mix_id"],
            control_mean_MPa=fc,ft_assumed_MPa=ft,ft_alt_MPa=alt_ft,ks=min(2.,1+sqrt(200/d)),
            fut_MPa=0.37*f150,V_test_kN=V,lower_kN=lb,eq48_kN=e,
            eq48_alt_ft_kN=eq48(b,d,rho,fc,alt_ft,f150),
            eq48_source_rho_kN=eq48(b,d,0.0267,fc,ft,f150),
            eq48_alt_ft_rho02_kN=eq48(b,d,min(rho,0.02),fc,alt_ft,f150),
            lower_minus_test_kN=lb-V,eq48_minus_test_kN=e-V))
    data=read("held_out.csv")
    assert len(data)==len(set((row['record_id'],row['split']) for row in data))==166
    for result in results:
        held=[row for row in data if row["record_id"]==result["record_id"]]
        result["n_test"]=len(held)
        assert 4<=len(held)<=11
        for method in ["TO_RF_G1", "HTL_RF_G1", "TO_XGB_G2", "HTL_XGB_G2"]:
            result[method+"_kN"]=mean(float(x[method]) for x in held)
    return results

if __name__=="__main__":
    results=calculate()
    save("beam_results.csv",results)
    metrics=[]
    for subset,rows in [("All",results),("N",results[:12]),("M",results[12:])]:
        for k in ["lower_kN","eq48_kN","eq48_alt_ft_kN","eq48_source_rho_kN","eq48_alt_ft_rho02_kN",
                  "TO_RF_G1_kN","HTL_RF_G1_kN","TO_XGB_G2_kN","HTL_XGB_G2_kN"]:
            s=scores([r["V_test_kN"] for r in rows],[r[k] for r in rows])
            metrics.append(dict(subset=subset,calculation=k,**s))
            print(f"{subset:4} {k:23} RMSE {s['RMSE_kN']:6.2f}  MAE {s['MAE_kN']:6.2f} kN")
    save("summary.csv",metrics)
