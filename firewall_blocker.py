# firewall_blocker.py
# Simple wrapper around PowerShell Windows Firewall commands.
# Requires running Python as Administrator for these to work.

import subprocess
import shlex

def block_ip(ip, rule_name=None, direction='Inbound'):
    if rule_name is None:
        rule_name = f"AI_BLOCK_{ip}"
    cmd = f"New-NetFirewallRule -DisplayName '{rule_name}' -Direction {direction} -RemoteAddress {ip} -Action Block"
    # use powershell to run cmd
    proc = subprocess.run(["powershell", "-Command", cmd], capture_output=True, text=True, shell=True)
    return proc

def unblock_ip(ip_or_rule):
    # try by rule name or remote address
    if ip_or_rule.startswith("AI_BLOCK_"):
        cmd = f"Get-NetFirewallRule -DisplayName '{ip_or_rule}' | Remove-NetFirewallRule"
    else:
        # remove rules that match remote address
        cmd = f"Get-NetFirewallRule | Where-Object {{ (Get-NetFirewallAddressFilter -AssociatedNetFirewallRule $_).RemoteAddress -match '{ip_or_rule}' }} | Remove-NetFirewallRule"
    proc = subprocess.run(["powershell", "-Command", cmd], capture_output=True, text=True, shell=True)
    return proc

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python firewall_blocker.py block|unblock <ip_or_rule>")
        sys.exit(1)
    op = sys.argv[1]
    target = sys.argv[2]
    if op == "block":
        r = block_ip(target)
        print(r.stdout, r.stderr)
    else:
        r = unblock_ip(target)
        print(r.stdout, r.stderr)
