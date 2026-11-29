# Maple cross-check of the cases in tests/test_checkpdesol.py: one self-contained block per case, printing
# its name and expected verdict, then pdetest's residuals (0 where satisfied) and each limit condition as
# "computed = expected". Left out: the series cases pdetest can't decide (see the comments in CASES).
# To run every block at once:
#     read "<path to exactpde>/tests/maple/checkpdesol_cases.mpl";

restart; "KdV soliton: expect True";
pde := diff(u(x,t),t) + diff(u(x,t),x,x,x) - 6*u(x,t)*diff(u(x,t),x):
sol := u(x,t) = -c/2*sech(sqrt(c)/2*(x - c*t - a))^2:
pdetest(sol, pde) assuming c > 0;
limit(rhs(sol), x = infinity) = 0 assuming c > 0;  limit(rhs(sol), x = -infinity) = 0 assuming c > 0;

restart; "KdV soliton, missing factor c: expect False";
pde := diff(u(x,t),t) + diff(u(x,t),x,x,x) - 6*u(x,t)*diff(u(x,t),x):
sol := u(x,t) = -sech(sqrt(c)/2*(x - c*t - a))^2/2:
pdetest(sol, pde) assuming c > 0;
limit(rhs(sol), x = infinity) = 0 assuming c > 0;  limit(rhs(sol), x = -infinity) = 0 assuming c > 0;

restart; "heat kernel: expect True";
pde := diff(u(x,t),t) - k*diff(u(x,t),x,x):
sol := u(x,t) = exp(-x^2/(4*k*t))/(2*sqrt(Pi*k*t)):
pdetest(sol, pde) assuming k > 0, t > 0;
limit(rhs(sol), x = infinity) = 0 assuming k > 0, t > 0;  limit(rhs(sol), x = -infinity) = 0 assuming k > 0, t > 0;

restart; "heat kernel, wrong exponent: expect False";
pde := diff(u(x,t),t) - k*diff(u(x,t),x,x):
sol := u(x,t) = exp(-x^2/(2*k*t))/(2*sqrt(Pi*k*t)):
pdetest(sol, pde) assuming k > 0, t > 0;
limit(rhs(sol), x = infinity) = 0 assuming k > 0, t > 0;  limit(rhs(sol), x = -infinity) = 0 assuming k > 0, t > 0;

restart; "heat, error-function step: expect True";
pde := diff(u(x,t),t) - k*diff(u(x,t),x,x):
sol := u(x,t) = 1/2 + erf(x/sqrt(4*k*t))/2:
pdetest(sol, pde) assuming k > 0, t > 0;
limit(rhs(sol), x = -infinity) = 0 assuming k > 0, t > 0;  limit(rhs(sol), x = infinity) = 1 assuming k > 0, t > 0;

restart; "heat, error-function step, wrong limit: expect False";
pde := diff(u(x,t),t) - k*diff(u(x,t),x,x):
sol := u(x,t) = 1/2 + erf(x/sqrt(4*k*t))/2:
pdetest(sol, pde) assuming k > 0, t > 0;
limit(rhs(sol), x = -infinity) = 0 assuming k > 0, t > 0;  limit(rhs(sol), x = infinity) = 0 assuming k > 0, t > 0;

restart; "heat, error-function step, initial step: expect True";
pde := diff(u(x,t),t) - k*diff(u(x,t),x,x):
sol := u(x,t) = 1/2 + erf(x/sqrt(4*k*t))/2:
pdetest(sol, pde) assuming k > 0, t > 0;
limit(rhs(sol), t = 0, right) = piecewise(x < 0, 0, 1) assuming k > 0, x > 0;
limit(rhs(sol), t = 0, right) = piecewise(x < 0, 0, 1) assuming k > 0, x < 0;

restart; "heat, error-function step, reversed initial step: expect False";
pde := diff(u(x,t),t) - k*diff(u(x,t),x,x):
sol := u(x,t) = 1/2 + erf(x/sqrt(4*k*t))/2:
pdetest(sol, pde) assuming k > 0, t > 0;
limit(rhs(sol), t = 0, right) = piecewise(x < 0, 1, 0) assuming k > 0, x > 0;
limit(rhs(sol), t = 0, right) = piecewise(x < 0, 1, 0) assuming k > 0, x < 0;

restart; "Schrodinger fundamental solution: expect True";
pde := diff(u(x,t),t) - I*diff(u(x,t),x,x):
sol := u(x,t) = exp(I*x^2/(4*t))/sqrt(4*Pi*I*t):
pdetest(sol, pde) assuming t > 0;

restart; "Schrodinger fundamental solution, wrong phase: expect False";
pde := diff(u(x,t),t) - I*diff(u(x,t),x,x):
sol := u(x,t) = exp(I*x^2/(2*t))/sqrt(4*Pi*I*t):
pdetest(sol, pde) assuming t > 0;

restart; "viscous Burgers, self-similar: expect True";
pde := diff(u(x,t),t) + u(x,t)*diff(u(x,t),x) - diff(u(x,t),x,x):
sol := u(x,t) = -2*exp(-x^2/(4*t))/(sqrt(Pi*t)*(erf(x/(2*sqrt(t))) + 2)):
pdetest(sol, pde) assuming t > 0;

restart; "viscous Burgers, self-similar, missing factor -2: expect False";
pde := diff(u(x,t),t) + u(x,t)*diff(u(x,t),x) - diff(u(x,t),x,x):
sol := u(x,t) = exp(-x^2/(4*t))/(sqrt(Pi*t)*(erf(x/(2*sqrt(t))) + 2)):
pdetest(sol, pde) assuming t > 0;

restart; "inviscid Burgers, linear data: expect True";
pde := diff(u(x,t),t) + u(x,t)*diff(u(x,t),x):
sol := u(x,t) = x/(1 + t):
pdetest(sol, [pde, u(x,0) = x]) assuming t > -1;

restart; "inviscid Burgers, linear data, wrong rate: expect False";
pde := diff(u(x,t),t) + u(x,t)*diff(u(x,t),x):
sol := u(x,t) = x/(1 + 2*t):
pdetest(sol, [pde, u(x,0) = x]) assuming t > -1;

restart; "inviscid Burgers, rarefaction and shock: expect True";
pde := diff(u(x,t),t) + u(x,t)*diff(u(x,t),x):
# each branch of u = piecewise(x < -1, 1, x < -t, -1, x < t, x/t, 1), for 0 < t < 1, on its own
map(branch -> pdetest(u(x,t) = branch, pde), [1, -1, x/t, 1]);

restart; "inviscid Burgers, rarefaction and shock, wrong fan: expect False";
pde := diff(u(x,t),t) + u(x,t)*diff(u(x,t),x):
# each branch of u = piecewise(x < -1, 1, x < -t, -1, x < t, x/(2*t), 1), for 0 < t < 1, on its own
map(branch -> pdetest(u(x,t) = branch, pde), [1, -1, x/(2*t), 1]);

restart; "d'Alembert's formula: expect True";
pde := diff(u(x,t),t,t) - c^2*diff(u(x,t),x,x):
sol := u(x,t) = (g(x + c*t) + g(x - c*t))/2 + Int(h(s), s = x - c*t .. x + c*t)/(2*c):
pdetest(sol, [pde, u(x,0) = g(x), D[2](u)(x,0) = h(x)]) assuming c > 0;

restart; "d'Alembert's formula, wrong sign: expect False (the PDE still holds)";
pde := diff(u(x,t),t,t) - c^2*diff(u(x,t),x,x):
sol := u(x,t) = (g(x + c*t) - g(x - c*t))/2 + Int(h(s), s = x - c*t .. x + c*t)/(2*c):
pdetest(sol, [pde, u(x,0) = g(x), D[2](u)(x,0) = h(x)]) assuming c > 0;

restart; "Fisher-KPP travelling wave: expect True";
pde := diff(u(x,t),t) - diff(u(x,t),x,x) - u(x,t)*(1 - u(x,t)):
sol := u(x,t) = (1 + C*exp((x - 5*t/sqrt(6))/sqrt(6)))^(-2):
pdetest(sol, pde) assuming C > 0;
limit(rhs(sol), x = -infinity) = 1 assuming C > 0;  limit(rhs(sol), x = infinity) = 0 assuming C > 0;

restart; "Fisher-KPP travelling wave, wrong speed: expect False";
pde := diff(u(x,t),t) - diff(u(x,t),x,x) - u(x,t)*(1 - u(x,t)):
sol := u(x,t) = (1 + C*exp((x - t)/sqrt(6)))^(-2):
pdetest(sol, pde) assuming C > 0;
limit(rhs(sol), x = -infinity) = 1 assuming C > 0;  limit(rhs(sol), x = infinity) = 0 assuming C > 0;

restart; "Liouville's equation, general solution: expect True";
pde := diff(u(x,y),x,y) - exp(u(x,y)):
sol := u(x,y) = log(2*diff(f(x),x)*diff(g(y),y)/(f(x) + g(y))^2):
pdetest(sol, pde);

restart; "Liouville's equation, missing factor 2: expect False";
pde := diff(u(x,y),x,y) - exp(u(x,y)):
sol := u(x,y) = log(diff(f(x),x)*diff(g(y),y)/(f(x) + g(y))^2):
pdetest(sol, pde);

restart; "sine-Gordon kink: expect True";
pde := diff(u(x,t),t,t) - diff(u(x,t),x,x) + sin(u(x,t)):
sol := u(x,t) = 4*arctan(exp((x - 3*t/5)/sqrt(1 - (3/5)^2))):
simplify(pdetest(sol, pde));
limit(rhs(sol), x = -infinity) = 0 assuming t::real;  limit(rhs(sol), x = infinity) = 2*Pi assuming t::real;

restart; "sine-Gordon kink, no Lorentz factor: expect False";
pde := diff(u(x,t),t,t) - diff(u(x,t),x,x) + sin(u(x,t)):
sol := u(x,t) = 4*arctan(exp(x - 3*t/5)):
simplify(pdetest(sol, pde));
limit(rhs(sol), x = -infinity) = 0 assuming t::real;  limit(rhs(sol), x = infinity) = 2*Pi assuming t::real;

restart; "cubic NLS bright soliton: expect True";
pde := I*diff(u(x,t),t) + diff(u(x,t),x,x) + 2*conjugate(u(x,t))*u(x,t)^2:
sol := u(x,t) = a*sech(a*x)*exp(I*a^2*t):
simplify(evalc(eval(pde, sol))) assuming x::real, t::real, a > 0;

restart; "cubic NLS bright soliton, wrong phase: expect False";
pde := I*diff(u(x,t),t) + diff(u(x,t),x,x) + 2*conjugate(u(x,t))*u(x,t)^2:
sol := u(x,t) = a*sech(a*x)*exp(-I*a^2*t):
simplify(evalc(eval(pde, sol))) assuming x::real, t::real, a > 0;

restart; "Scherk's minimal surface: expect True";
pde := (1 + diff(u(x,y),y)^2)*diff(u(x,y),x,x) - 2*diff(u(x,y),x)*diff(u(x,y),y)*diff(u(x,y),x,y) + (1 + diff(u(x,y),x)^2)*diff(u(x,y),y,y):
sol := u(x,y) = log(cos(y)/cos(x)):
simplify(pdetest(sol, pde)) assuming -Pi/2 < x, x < Pi/2, -Pi/2 < y, y < Pi/2;

restart; "Scherk's minimal surface, product: expect False";
pde := (1 + diff(u(x,y),y)^2)*diff(u(x,y),x,x) - 2*diff(u(x,y),x)*diff(u(x,y),y)*diff(u(x,y),x,y) + (1 + diff(u(x,y),x)^2)*diff(u(x,y),y,y):
sol := u(x,y) = log(cos(y)*cos(x)):
simplify(pdetest(sol, pde)) assuming -Pi/2 < x, x < Pi/2, -Pi/2 < y, y < Pi/2;

restart; "Tricomi equation, polynomial solution: expect True";
pde := diff(u(x,y),x,x) + x*diff(u(x,y),y,y):
sol := u(x,y) = y^2 - x^3/3:
pdetest(sol, pde);

restart; "Tricomi equation, wrong sign: expect False";
pde := diff(u(x,y),x,x) + x*diff(u(x,y),y,y):
sol := u(x,y) = y^2 + x^3/3:
pdetest(sol, pde);

restart; "beam equation: expect True";
pde := diff(u(x,t),t,t) + K*diff(u(x,t),x,x,x,x):
sol := u(x,t) = sin(c*x)*cos(sqrt(K)*c^2*t):
pdetest(sol, pde) assuming K > 0, c > 0;

restart; "beam equation, wrong frequency: expect False";
pde := diff(u(x,t),t,t) + K*diff(u(x,t),x,x,x,x):
sol := u(x,t) = sin(c*x)*cos(K*c^2*t):
pdetest(sol, pde) assuming K > 0, c > 0;

restart; "heat in two dimensions: expect True";
pde := diff(u(x,y,t),t) - diff(u(x,y,t),x,x) - diff(u(x,y,t),y,y):
sol := u(x,y,t) = exp(-2*t)*sin(x)*sin(y):
pdetest(sol, [pde, u(0,y,t) = 0, u(x,0,t) = 0]);

restart; "heat in two dimensions, wrong decay: expect False";
pde := diff(u(x,y,t),t) - diff(u(x,y,t),x,x) - diff(u(x,y,t),y,y):
sol := u(x,y,t) = exp(-t)*sin(x)*sin(y):
pdetest(sol, [pde, u(0,y,t) = 0, u(x,0,t) = 0]);

restart; "heat, Robin condition: expect True";
pde := diff(u(x,t),t) - diff(u(x,t),x,x):
sol := u(x,t) = exp(-mu^2*t)*(mu*cos(mu*x) + sin(mu*x)):
pdetest(sol, [pde, D[1](u)(0,t) - u(0,t) = 0]);

restart; "heat, Robin condition with the wrong sign: expect False";
pde := diff(u(x,t),t) - diff(u(x,t),x,x):
sol := u(x,t) = exp(-mu^2*t)*(mu*cos(mu*x) + sin(mu*x)):
pdetest(sol, [pde, D[1](u)(0,t) + u(0,t) = 0]);

restart; "heat, periodic conditions: expect True";
pde := diff(u(x,t),t) - diff(u(x,t),x,x):
sol := u(x,t) = exp(-t)*cos(x):
pdetest(sol, [pde, u(-Pi,t) = u(Pi,t), D[1](u)(-Pi,t) = D[1](u)(Pi,t)]);

restart; "heat, periodic value but not slope: expect False";
pde := diff(u(x,t),t) - diff(u(x,t),x,x):
sol := u(x,t) = exp(-t/4)*cos(x/2):
pdetest(sol, [pde, u(-Pi,t) = u(Pi,t), D[1](u)(-Pi,t) = D[1](u)(Pi,t)]);

restart; "Laplace, decay at infinity: expect True";
pde := diff(u(x,y),x,x) + diff(u(x,y),y,y):
sol := u(x,y) = exp(-y)*sin(x):
pdetest(sol, [pde, u(0,y) = 0]);
limit(rhs(sol), y = infinity) = 0 assuming x::real;

restart; "Laplace, wrong value at infinity: expect False";
pde := diff(u(x,y),x,x) + diff(u(x,y),y,y):
sol := u(x,y) = exp(-y)*sin(x):
pdetest(sol, [pde, u(0,y) = 0]);
limit(rhs(sol), y = infinity) = 1 assuming x::real;

restart; "Poisson's equation: expect True";
pde := diff(u(x,y),x,x) + diff(u(x,y),y,y) - 2:
sol := u(x,y) = x^2:
pdetest(sol, [pde, u(0,y) = 0]);

restart; "transport with variable coefficients: expect True";
pde := x*diff(u(x,y),x) - y*diff(u(x,y),y):
sol := u(x,y) = x*y:
pdetest(sol, pde);

restart; "transport with variable coefficients, wrong solution: expect False";
pde := x*diff(u(x,y),x) - y*diff(u(x,y),y):
sol := u(x,y) = x + y:
pdetest(sol, pde);

restart; "Laplace in three dimensions, fundamental solution: expect True";
pde := diff(u(x,y,z),x,x) + diff(u(x,y,z),y,y) + diff(u(x,y,z),z,z):
sol := u(x,y,z) = -1/(4*Pi*sqrt(x^2 + y^2 + z^2)):
pdetest(sol, pde);
limit(rhs(sol), x = infinity) = 0;  limit(rhs(sol), z = -infinity) = 0;

restart; "Laplace in three dimensions, wrong power: expect False";
pde := diff(u(x,y,z),x,x) + diff(u(x,y,z),y,y) + diff(u(x,y,z),z,z):
sol := u(x,y,z) = -1/(4*Pi*(x^2 + y^2 + z^2)):
pdetest(sol, pde);
limit(rhs(sol), x = infinity) = 0;  limit(rhs(sol), z = -infinity) = 0;

restart; "heat kernel in three dimensions: expect True";
pde := diff(u(x,y,z,t),t) - k*(diff(u(x,y,z,t),x,x) + diff(u(x,y,z,t),y,y) + diff(u(x,y,z,t),z,z)):
sol := u(x,y,z,t) = (4*Pi*k*t)^(-3/2)*exp(-(x^2 + y^2 + z^2)/(4*k*t)):
pdetest(sol, pde) assuming k > 0, t > 0;
limit(rhs(sol), x = infinity) = 0 assuming k > 0, t > 0;  limit(rhs(sol), y = -infinity) = 0 assuming k > 0, t > 0;

restart; "heat kernel in three dimensions, one-dimensional power: expect False";
pde := diff(u(x,y,z,t),t) - k*(diff(u(x,y,z,t),x,x) + diff(u(x,y,z,t),y,y) + diff(u(x,y,z,t),z,z)):
sol := u(x,y,z,t) = (4*Pi*k*t)^(-1/2)*exp(-(x^2 + y^2 + z^2)/(4*k*t)):
pdetest(sol, pde) assuming k > 0, t > 0;
limit(rhs(sol), x = infinity) = 0 assuming k > 0, t > 0;  limit(rhs(sol), y = -infinity) = 0 assuming k > 0, t > 0;

restart; "spherical waves: expect True";
pde := diff(u(x,y,z,t),t,t) - c^2*(diff(u(x,y,z,t),x,x) + diff(u(x,y,z,t),y,y) + diff(u(x,y,z,t),z,z)):
sol := u(x,y,z,t) = (f(sqrt(x^2 + y^2 + z^2) + c*t) + g(sqrt(x^2 + y^2 + z^2) - c*t))/sqrt(x^2 + y^2 + z^2):
simplify(pdetest(sol, pde));

restart; "spherical waves, wrong power: expect False";
pde := diff(u(x,y,z,t),t,t) - c^2*(diff(u(x,y,z,t),x,x) + diff(u(x,y,z,t),y,y) + diff(u(x,y,z,t),z,z)):
sol := u(x,y,z,t) = (f(sqrt(x^2 + y^2 + z^2) + c*t) + g(sqrt(x^2 + y^2 + z^2) - c*t))/(x^2 + y^2 + z^2):
simplify(pdetest(sol, pde));

restart; "rectangular membrane, normal mode: expect True";
pde := diff(u(x,y,t),t,t) - c^2*(diff(u(x,y,t),x,x) + diff(u(x,y,t),y,y)):
sol := u(x,y,t) = (a*cos(c*sqrt((m*Pi/L)^2 + (j*Pi/H)^2)*t) + b*sin(c*sqrt((m*Pi/L)^2 + (j*Pi/H)^2)*t))*sin(m*Pi*x/L)*sin(j*Pi*y/H):
pdetest(sol, [pde, u(0,y,t) = 0, u(L,y,t) = 0, u(x,0,t) = 0, u(x,H,t) = 0]) assuming m::posint, j::posint, L > 0, H > 0, c > 0;

restart; "rectangular membrane, wrong frequency: expect False";
pde := diff(u(x,y,t),t,t) - c^2*(diff(u(x,y,t),x,x) + diff(u(x,y,t),y,y)):
sol := u(x,y,t) = (a*cos(c*(m*Pi/L + j*Pi/H)*t) + b*sin(c*(m*Pi/L + j*Pi/H)*t))*sin(m*Pi*x/L)*sin(j*Pi*y/H):
pdetest(sol, [pde, u(0,y,t) = 0, u(L,y,t) = 0, u(x,0,t) = 0, u(x,H,t) = 0]) assuming m::posint, j::posint, L > 0, H > 0, c > 0;

restart; "eikonal equation in three dimensions: expect True";
pde := diff(u(x,y,z),x)^2 + diff(u(x,y,z),y)^2 + diff(u(x,y,z),z)^2 - 1:
sol := u(x,y,z) = sqrt(x^2 + y^2 + z^2):
simplify(pdetest(sol, pde));

restart; "eikonal equation in three dimensions, squared distance: expect False";
pde := diff(u(x,y,z),x)^2 + diff(u(x,y,z),y)^2 + diff(u(x,y,z),z)^2 - 1:
sol := u(x,y,z) = (x^2 + y^2 + z^2)/2:
simplify(pdetest(sol, pde));

restart; "heat series, no conditions: expect True";
pde := diff(u(x,t),t) - k*diff(u(x,t),x,x):
sol := u(x,t) = Sum(2/L*Int(f(s)*sin(n*Pi*s/L), s = 0 .. L)*exp(-k*n^2*Pi^2*t/L^2)*sin(n*Pi*x/L), n = 1 .. infinity):
pdetest(sol, pde) assuming k > 0, L > 0;
