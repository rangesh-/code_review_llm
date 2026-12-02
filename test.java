package com.example.lld;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;

public class Splitwise {


}
	
	public class User {
		String userId;
		String name;
		String email;
	}
	public class Expense {
		String expenseId;
		double amount;
		String description;
		String date;
		String paidUserId;
		List<Split> splits;
	}
	public enum SplitType {
		EQUAL,
		PERCENTAGE,
		EXACT
	}
	public class Split {
		String splitId;
		String userId;
		double amount;
	}
	
	public class Balance {
		String fromUserId;
		String toUserId;
		double amount;
	}
	
	
	class ExpenseService {
		
		HashMap<Integer,Expense> expenses = new HashMap<>();
	    private final BalanceService balanceService;

	    ExpenseService(BalanceService balanceService) {
	        this.balanceService = balanceService;
	    }
		public void addExpense(Expense expense) {
			balanceService.updateBalance(expense);
			expenses.put(expense.expenseId.hashCode(), expense);
		}
		
		
		public List<Expense> getExpenses(String groupId) {
			// Logic to retrieve expenses for a group
			return new ArrayList<>();
		}
	}
	
	public class BalanceService {
	    private Map<String,List<Balance>> balances = new HashMap<>();
		
		public void updateBalance(Expense expense) {
			// Logic to update balance between users
			  //credit 
			String payerid = expense.paidUserId;
			
			for(Split split: expense.splits) {
				 if (split.userId.equals(payerid)) {
		                continue;
		            }
		            update(split.userId,payerid,split.amount);
		            update(payerid, split.userId, -split.amount);
			}
			
		}
		
		private void update(String payerid, String otheruserid,double amount) {
			// TODO Auto-generated method stub
			
			  if (!balances.containsKey(payerid)) {
		            balances.put(payerid, new ArrayList<>());
		        }
	        List<Balance> userBalances = balances.get(payerid);
	        for(Balance balance : userBalances) {
	            if(balance.toUserId.equals(otheruserid)) {
	                balance.amount += amount;
	                return;
	            }
	        }
	        Balance newBalance = new Balance();
	        newBalance.fromUserId = payerid;
	        newBalance.toUserId = otheruserid;
	        newBalance.amount = amount;
	        userBalances.add(newBalance);

		}

		public List<Balance> getBalances(String userId) {
			return balances.getOrDefault(userId, new ArrayList<>());
		}
	}


