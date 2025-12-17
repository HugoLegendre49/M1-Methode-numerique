import numpy as np
import scipy.linalg as la 
import matplotlib.pyplot as plt
import scipy.integrate

def newton(F, JF, x0, tolerence, max_iter):
    e = 2*tolerence
    n = 0
    x = x0
    while e > tolerence and n < max_iter:
        x = x-la.solve(JF(x),F(x))
        e = la.norm(F(x))
        n += 1

    if n<max_iter:
        return x
    else:
        print("Newton n'a pas convergé")
        assert False

def euler_implicite(f, Jxf, x0, T, N, tolerance, max_iter):
    t= np.linspace(0,T,N)
    x = [x0]
    h = 0.2
    
    def F(ti, xi, yi):
        return yi-xi-h*f(ti,yi)
    def JF(ti,xi,yi):
        return np.eye(len(xi))-h*Jxf(ti,yi)
    
    for i in range(N-1):
        x.append(newton(lambda yi: F(t[i+1], x[i], yi), lambda yi: JF(t[i+1], x[i], yi), x[i], tolerance, max_iter))
    return x,t 

def euler_explicit(f,T,u0,n,verbose=False):
    t= np.linspace(0,T,n)
    uj = [u0]
    for i in range(n-1):
        uj.append(uj[i]+(t[i+1]-t[i])*f(t[i],uj[i]))
    return uj,t

def g(x):
    return x**3 - 4*x -1

def Jg(x):
    return 3*x**2 - 4

def systeme(x):
    return np.array([(np.cos(x[0])-np.sin(x[1])),
                    (np.exp(x[0])-np.cos(x[1]))])

def Jsysteme(x):
    return np.array([[-np.sin(x[0]),-np.cos(x[1])],
                    [np.exp(x[0]),np.sin(x[1])]])



print(newton(g, Jg, 1.5, 1e-10, 100), g(2.11490754))

print(systeme([0.5,0.5]))
print(newton(systeme, Jsysteme, [0.5, 0.5], 1e-10, 100))

def f(t,x):
    eps = 0.1
    return (1/eps) * (-2*x + np.sin(t))

def Jf(t,x):
    eps = 0.1
    return (1/eps) * (-2) * np.eye(len(x))

f0 = 1

x_implicit, t_imp = euler_implicite(f, Jf, np.array([f0]), 10, 100, 1e-10, 10000)
x_explicit, t_exp = euler_explicit(f, 10, f0, 100)
x_integrate = scipy.integrate.odeint(lambda x, t: f(t, x), f0, t_exp)

# normaliser les formats :
xp_imp = np.array(x_implicit).reshape(len(t_imp), -1)
# si c'est un système d'équations, on peut tracer la première composante
plt.plot(t_exp, x_explicit, label='explicit')
plt.plot(t_exp, x_integrate, label='odeint')
plt.plot(t_imp, xp_imp[:, 0], label='implicit')
plt.legend()
plt.show()