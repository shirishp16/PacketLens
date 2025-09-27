"""
Run:
    python packet_to_flows.py input_packets.csv output_flows.csv

Input CSV:
    time, src_ip, dst_ip, src_port, dst_port, protocol, length, flags

Output CSV:
    src_ip, dst_ip, src_port, dst_port, protocol, total_packets, total_bytes,
    duration, avg_pkt_size, packets_per_sec, bytes_per_sec, tcp_flags_syn,
    tcp_flags_ack, tcp_flags_fin, tcp_flags_rst, tcp_flags_psh, tcp_flags_urg,
    payload_entropy, flow_id
"""

import pandas as pd
import numpy as np
import argparse
import sys
from collections import defaultdict
import math
from datetime import datetime

def calculate_entropy(data):
    if len(data) == 0:
        return 0.0
    
    byte_counts = defaultdict(int)
    for byte_val in data:
        byte_counts[byte_val] += 1
    
    entropy = 0.0
    data_len = len(data)
    for count in byte_counts.values():
        if count > 0:
            p = count / data_len
            entropy -= p * math.log2(p)
    
    return entropy

def extract_tcp_flags(flags_str):
    if pd.isna(flags_str) or flags_str == '':
        return {'syn': 0, 'ack': 0, 'fin': 0, 'rst': 0, 'psh': 0, 'urg': 0}
    
    flags_str = str(flags_str).upper()
    return {
        'syn': 1 if 'S' in flags_str else 0,
        'ack': 1 if 'A' in flags_str else 0,
        'fin': 1 if 'F' in flags_str else 0,
        'rst': 1 if 'R' in flags_str else 0,
        'psh': 1 if 'P' in flags_str else 0,
        'urg': 1 if 'U' in flags_str else 0
    }

def aggregate_packets_to_flows(df):
    print("Packets -> flows:")
    
    # Group by 5-tuple
    flow_groups = df.groupby(['src_ip', 'dst_ip', 'src_port', 'dst_port', 'protocol'])
    
    flows = []
    flow_id = 0
    
    for (src_ip, dst_ip, src_port, dst_port, protocol), group in flow_groups:
        flow_id += 1
        
        # Timestamp
        group_sorted = group.sort_values('time')
        
        # Packets & Bytes
        total_packets = len(group_sorted)
        total_bytes = group_sorted['length'].sum()
        
        # Times
        start_time = group_sorted['time'].min()
        end_time = group_sorted['time'].max()
        duration = end_time - start_time
        duration = max(duration, 0.001)  # Avoid division by zero
        
        # Rates
        packets_per_sec = total_packets / duration
        bytes_per_sec = total_bytes / duration
        avg_pkt_size = total_bytes / total_packets if total_packets > 0 else 0
        
        # TCP flags
        tcp_flags = {'syn': 0, 'ack': 0, 'fin': 0, 'rst': 0, 'psh': 0, 'urg': 0}
        if protocol == 'TCP' and 'flags' in group_sorted.columns:
            for flags_str in group_sorted['flags'].dropna():
                flags = extract_tcp_flags(flags_str)
                for flag in tcp_flags:
                    tcp_flags[flag] += flags[flag]
        
        # Payload entropy
        if 'length' in group_sorted.columns:
            lengths = group_sorted['length'].values
            length_bytes = []
            for length in lengths:
                length_bytes.extend([(length >> 8) & 0xFF, length & 0xFF])
            payload_entropy = calculate_entropy(length_bytes)
        else:
            payload_entropy = 0.0
        
        # Create flow
        flow = {
            'flow_id': flow_id,
            'src_ip': src_ip,
            'dst_ip': dst_ip,
            'src_port': src_port,
            'dst_port': dst_port,
            'protocol': protocol,
            'total_packets': total_packets,
            'total_bytes': total_bytes,
            'duration': duration,
            'avg_pkt_size': avg_pkt_size,
            'packets_per_sec': packets_per_sec,
            'bytes_per_sec': bytes_per_sec,
            'tcp_flags_syn': tcp_flags['syn'],
            'tcp_flags_ack': tcp_flags['ack'],
            'tcp_flags_fin': tcp_flags['fin'],
            'tcp_flags_rst': tcp_flags['rst'],
            'tcp_flags_psh': tcp_flags['psh'],
            'tcp_flags_urg': tcp_flags['urg'],
            'payload_entropy': payload_entropy,
            'start_time': start_time,
            'end_time': end_time
        }
        
        flows.append(flow)
    
    return pd.DataFrame(flows)

def main():
    parser = argparse.ArgumentParser(description='Convert packet CSV to flow CSV')
    parser.add_argument('input_file', help='Input packet CSV file')
    parser.add_argument('output_file', help='Output flow CSV file')
    parser.add_argument('--timeout', type=float, default=300.0, 
                       help='Flow timeout in seconds (default: 300)')
    
    args = parser.parse_args()
    
    try:
        # Read CSV
        print(f"Reading packet data from {args.input_file}...")
        
        try:
            df = pd.read_csv(args.input_file, low_memory=False)
        except UnicodeDecodeError:
            print('Warning: UTF-8 decode failed. Retrying with latin-1...')
            df = pd.read_csv(args.input_file, encoding='latin-1', low_memory=False)
        
        
        # Validate
        required_cols = ['time', 'src_ip', 'dst_ip', 'src_port', 'dst_port', 'protocol', 'length']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            # Wireshark headers
            cols_lower = {c.lower(): c for c in df.columns}
            mapping = {}
            if 'time' not in df.columns and 'time' in cols_lower:
                mapping[cols_lower['time']] = 'time'
            if 'src_ip' not in df.columns and 'source' in cols_lower:
                mapping[cols_lower['source']] = 'src_ip'
            if 'dst_ip' not in df.columns and 'destination' in cols_lower:
                mapping[cols_lower['destination']] = 'dst_ip'
            if 'protocol' not in df.columns and 'protocol' in cols_lower:
                mapping[cols_lower['protocol']] = 'protocol'
            if 'length' not in df.columns and 'length' in cols_lower:
                mapping[cols_lower['length']] = 'length'
            if mapping:
                df = df.rename(columns=mapping)

            # Ports and flags from Info
            import re
            if 'src_port' not in df.columns or 'dst_port' not in df.columns or 'flags' not in df.columns:
                info_col = None
                for cand in ['Info', 'info', 'Summary', 'summary']:
                    if cand in df.columns:
                        info_col = cand
                        break
                if info_col is not None:
                    # Extract ports
                    def extract_ports(s):
                        if not isinstance(s, str):
                            return (None, None)
                        m = re.search(r'(\d+)\s*[→>\-]\s*(\d+)', s)
                        if m:
                            a, b = m.group(1), m.group(2)
                            return (int(a), int(b))
                        m = re.search(r'(?:src|sport)[:=]\s*(\d+)', s, re.I)
                        n = re.search(r'(?:dst|dport)[:=]\s*(\d+)', s, re.I)
                        if m and n:
                            return (int(m.group(1)), int(n.group(1)))
                        return (None, None)
                    def extract_flags(s):
                        if not isinstance(s, str):
                            return ''
                        flags = []
                        for name, letter in [('SYN','S'),('ACK','A'),('FIN','F'),('RST','R'),('PSH','P'),('URG','U')]:
                            if re.search(r'\[' + name + r'\]', s, re.I):
                                flags.append(letter)
                        return ''.join(flags)
                    if 'src_port' not in df.columns:
                        df['src_port'] = df[info_col].apply(lambda s: extract_ports(s)[0])
                    if 'dst_port' not in df.columns:
                        df['dst_port'] = df[info_col].apply(lambda s: extract_ports(s)[1])
                    if 'flags' not in df.columns:
                        df['flags'] = df[info_col].apply(extract_flags)

            # Missing columns after attempt
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                print(f"Error: Missing required columns: {missing_cols}")
                print(f"Available columns: {list(df.columns)}")
                sys.exit(1)

        print(f"Loaded {len(df)} packets")
        print(f"Columns: {list(df.columns)}")
        
        # Time -> numeric
        if df['time'].dtype == 'object':
            try:
                df['time'] = pd.to_datetime(df['time']).astype('int64') / 1e9
            except:
                print("Warning: Could not convert time column to numeric")
        
        # To flows
        flows_df = aggregate_packets_to_flows(df)
        
        # Save
        print(f"Saving {len(flows_df)} flows to {args.output_file}...")
        flows_df.to_csv(args.output_file, index=False)
        
        print("Flow aggregation complete!")
        print(f"Generated {len(flows_df)} flows from {len(df)} packets")
        print(f"Average packets per flow: {len(df) / len(flows_df):.2f}")
        
        # Sample flows
        print("\nSample flows:")
        print(flows_df.head())
        
    except FileNotFoundError:
        print(f"Error: Input file '{args.input_file}' not found")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
