% Single-Sided EO Comb — Large-Signal IQ Modulator
% Null-biased child MZMs, quadrature RF drive
% Teeth appear at odd harmonics: f_rep, 3f_rep, 5f_rep, ...

clear; clc; close all;

%% Parameters
f_rep = 15e9;   % RF drive frequency (Hz)
beta  = 7;      % Modulation index (rad) — ~7 gives flattest 5 teeth

% Time vector
N = 2^14;
T = 50 / f_rep;             % 50 RF periods for good freq resolution
t = linspace(0, T, N);

%% IQ Modulator
E_I   = sin(beta * cos(2*pi*f_rep*t));  % I arm (null-biased MZM)
E_Q   = sin(beta * sin(2*pi*f_rep*t));  % Q arm (null-biased MZM)
E_out = E_I + 1j*E_Q;                  % 90 deg optical phase (parent MZM)

%% Spectrum
f    = (-N/2 : N/2-1) / T;             % Frequency axis (Hz)
S    = fftshift(fft(E_out)) / N;
P_dB = 20*log10(abs(S) / max(abs(S))); % Normalised power (dB)

%% --- Figure 1: Spectrum at one f_rep ---
figure(1);
plot(f/f_rep, P_dB, 'LineWidth', 1.2); hold on
xlim([-11 11]); ylim([-60 5])
xlabel('Frequency offset (× f_{rep})')
ylabel('Power (dB, normalised)')
title(sprintf('Single-Sided EO Comb  |  \\beta = %g rad  |  f_{rep} = %g GHz', ...
    beta, f_rep/1e9))
grid on

% Mark odd harmonic teeth
for n = 1:2:9
    mask = (f/f_rep > n-0.4) & (f/f_rep < n+0.4);
    [pk, ~] = max(P_dB(mask));
    plot(n, pk, 'rv', 'MarkerFaceColor','r', 'MarkerSize', 8)
    text(n, pk+3, sprintf('%d\\times', n), ...
        'HorizontalAlignment','center', 'FontSize', 8, 'Color','r')
end
xline(0, 'k--', 'Carrier', 'LabelHorizontalAlignment','left', 'FontSize', 8)
legend('Spectrum', 'Odd harmonic teeth', 'Location','northwest')

%% --- Figure 2: Sweep demo (10, 15, 20 GHz) ---
figure(2); hold on
f_reps  = [10 15 20] * 1e9;
colours = {'b','r',[0 0.6 0]};

for k = 1:length(f_reps)
    fr  = f_reps(k);
    t_k = linspace(0, 50/fr, N);
    E_k = sin(beta*cos(2*pi*fr*t_k)) + 1j*sin(beta*sin(2*pi*fr*t_k));
    f_k = (-N/2:N/2-1) * fr / 50;      % freq axis scaled to this f_rep
    S_k = fftshift(fft(E_k)) / N;
    P_k = 20*log10(abs(S_k) / max(abs(S_k)));
    plot(f_k/fr, P_k, 'Color', colours{k}, 'LineWidth', 1.2, ...
        'DisplayName', sprintf('f_{rep} = %g GHz', fr/1e9))
end

xlim([-11 11]); ylim([-60 5])
xlabel('Frequency offset (× f_{rep})')
ylabel('Power (dB, normalised)')
title(sprintf('Sweep Demo  |  \\beta = %g rad  |  normalised spectra overlap', beta))
grid on; legend; xline(0,'k--')

%% --- Figure 3: Tooth power vs beta ---
figure(3); hold on
betas      = 1:0.1:12;
odd_orders = 1:2:9;
colours3   = lines(length(odd_orders));

for ki = 1:length(odd_orders)
    n   = odd_orders(ki);
    pwr = 20*log10(abs(besselj(n, betas)));
    plot(betas, pwr, 'Color', colours3(ki,:), 'LineWidth', 1.2, ...
        'DisplayName', sprintf('n = %d', n))
end

xline(7, 'k--', '\beta = 7', 'LabelHorizontalAlignment','right')
ylim([-40 5]); xlim([1 12])
xlabel('\beta (rad)')
ylabel('Tooth power (dB, rel. to max)')
title('Bessel amplitude vs \beta for odd harmonic teeth')
grid on; legend('Location','southwest')
